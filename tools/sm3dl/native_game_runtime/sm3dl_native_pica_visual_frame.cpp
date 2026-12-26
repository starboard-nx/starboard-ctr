#include "sm3dl_native_pica_visual_frame.h"
#include "starboard_runtime_toggles.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_vertex_temporal_policy.h"
#include "fast/renderer3ds/pica_camera_temporal_policy.h"
#include "fast/renderer3ds/pica_factored_interpolation.h"
#include "sm3dl_native_pica_affine_layout.h"
#include "pica_vertex_program_cpu.h"
#include "starboard_title_identity.h"

#include <atomic>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <mutex>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__SWITCH__)
#include <switch/arm/counter.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

constexpr uint64_t FnvPrimePow(size_t count) noexcept {
    uint64_t result = 1ULL;
    uint64_t base = kFnvPrime;
    while (count != 0U) {
        if ((count & 1U) != 0U) {
            result *= base;
        }
        base *= base;
        count >>= 1U;
    }
    return result;
}

template <size_t BytesPerSlot>
constexpr std::array<uint64_t, 13> MakeFnvPrimePowTable() noexcept {
    std::array<uint64_t, 13> table{};
    for (size_t count = 0; count < table.size(); ++count) {
        table[count] = FnvPrimePow(count * BytesPerSlot);
    }
    return table;
}

constexpr auto kFnvPrimePow18 = MakeFnvPrimePowTable<18U>();
constexpr auto kFnvPrimePow22 = MakeFnvPrimePowTable<22U>();

constexpr uint64_t kFnvPrime2 = FnvPrimePow(2U);
constexpr uint64_t kFnvPrime4 = FnvPrimePow(4U);
constexpr uint64_t kFnvPrime8 = FnvPrimePow(8U);

// Tag bit 63 to keep Sm3dlPicaTemporalVertexProgram::InstanceId disjoint from
// Sm3dlPicaSharedArray::MutationIdentity() in the thread-local CPU program cache.
constexpr uint64_t kTemporalProgramIdentityTag = uint64_t{1} << 63U;

[[nodiscard]] inline uint64_t TemporalProgramCpuIdentity(
    const Sm3dlPicaTemporalVertexProgram& program) noexcept {
    if (program.InstanceId == 0U ||
        (program.InstanceId & kTemporalProgramIdentityTag) != 0U) {
        return 0U;
    }
    return kTemporalProgramIdentityTag | program.InstanceId;
}

template <typename Value>
__attribute__((always_inline)) inline void HashValue(uint64_t& hash, const Value& value) noexcept {
    static_assert(std::is_trivially_copyable_v<Value>);
    if constexpr (sizeof(Value) == 1U) {
        uint8_t byte = 0;
        std::memcpy(&byte, &value, 1U);
        hash = (hash ^ byte) * kFnvPrime;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 2U) {
        uint16_t word = 0;
        std::memcpy(&word, &value, 2U);
        if (word == 0U) {
            hash *= kFnvPrime2;
        } else if ((word >> 8U) == 0U) {
            hash = (hash ^ word) * kFnvPrime2;
        } else {
            hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
            hash = (hash ^ (word >> 8U)) * kFnvPrime;
        }
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 4U) {
        uint32_t word = 0;
        std::memcpy(&word, &value, 4U);
        if (word == 0U) {
            hash *= kFnvPrime4;
        } else if ((word >> 16U) == 0U) {
            hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
            hash = (hash ^ (word >> 8U)) * kFnvPrime;
            hash *= kFnvPrime2;
        } else {
            hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
            hash = (hash ^ ((word >> 8U) & 0xFFU)) * kFnvPrime;
            hash = (hash ^ ((word >> 16U) & 0xFFU)) * kFnvPrime;
            hash = (hash ^ (word >> 24U)) * kFnvPrime;
        }
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 8U) {
        uint64_t word = 0;
        std::memcpy(&word, &value, 8U);
        if (word == 0U) {
            hash *= kFnvPrime8;
        } else {
            hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
            hash = (hash ^ ((word >> 8U) & 0xFFU)) * kFnvPrime;
            hash = (hash ^ ((word >> 16U) & 0xFFU)) * kFnvPrime;
            hash = (hash ^ ((word >> 24U) & 0xFFU)) * kFnvPrime;
            const uint32_t hi = static_cast<uint32_t>(word >> 32U);
            if (hi == 0U) {
                hash *= kFnvPrime4;
            } else {
                hash = (hash ^ (hi & 0xFFU)) * kFnvPrime;
                hash = (hash ^ ((hi >> 8U) & 0xFFU)) * kFnvPrime;
                hash = (hash ^ ((hi >> 16U) & 0xFFU)) * kFnvPrime;
                hash = (hash ^ (hi >> 24U)) * kFnvPrime;
            }
        }
    } else {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
        for (size_t index = 0; index < sizeof(Value); ++index) {
            hash = (hash ^ bytes[index]) * kFnvPrime;
        }
    }
}

float InterpolateFinite(float previous, float current, float alpha) {
    if (!std::isfinite(previous) || !std::isfinite(current)) {
        return current;
    }
    return previous + (current - previous) * alpha;
}

inline bool SameFloatRowBits(const std::array<float, 4>& left, const std::array<float, 4>& right) noexcept {
    uint64_t leftLo = 0, leftHi = 0, rightLo = 0, rightHi = 0;
    std::memcpy(&leftLo, left.data(), 8U);
    std::memcpy(&rightLo, right.data(), 8U);
    std::memcpy(&leftHi, left.data() + 2U, 8U);
    std::memcpy(&rightHi, right.data() + 2U, 8U);
    return ((leftLo ^ rightLo) | (leftHi ^ rightHi)) == 0U;
}

bool SameBitsAsCurrent(const std::array<float, 4>& output, const std::array<float, 4>& current) {
    return SameFloatRowBits(output, current);
}

std::atomic<bool> gNw4cViewMatrixUniforms{false};

inline bool IsContinuousVertexUniform(size_t index, bool nw4cView) noexcept {
    // Native material slots 0x59 and 0x5C+ contain selectors/configuration.
    // Matrices, bone palettes, light values, colors and the 0x5A/0x5B
    // material vectors are continuous render inputs.
    if (index < 0x59U || index == 0x5AU || index == 0x5BU) return true;
    // Titles whose model shaders keep the projection in c86-c89 and the view
    // matrix in c90-c92 (Super Mario 3D Land): rows 0x59 and 0x5C are matrix
    // rows too. Left out, the view's depth row would step at the game's
    // rate while the other two rows are interpolated.
    return nw4cView && (index == 0x59U || index == 0x5CU);
}

bool IsContinuousVertexUniform(size_t index) {
    return IsContinuousVertexUniform(index, gNw4cViewMatrixUniforms.load(std::memory_order_relaxed));
}

// Per-vertex values of a draw may be blended between two game steps. Titles
// of the generic profile (Super Mario 3D Land): only for a program with a
// known model/view/projection transform. The 2D layer's text keeps the
// positions and texture coordinates of its glyphs in the vertex stream, and a
// digit of the timer that changed was drawn as a blend of two glyphs in the
// in-between frame.
// Desktop diagnostics: SM3DL_INTERP_DISABLE=<hex mask> turns parts of the
// in-between sample off. Bits 0-5: blending of vertex uniforms, fragment
// uniforms, viewport, blend constant colour, light binding, per-instance
// vertex values. Bits 8-10: pairs made by pipeline order, structural order,
// strict order are dropped (those draws count as unpaired).
uint32_t InterpDisableMask() {
    static const uint32_t mask = [] {
        const char* value = std::getenv("SM3DL_INTERP_DISABLE");
        return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 16)) : 0U;
    }();
    return mask;
}

// Pairs made by order instead of by identity (structural and pipeline
// order): the draws are alike, but nothing says they are the same object.
// Effects draw their particles this way, each with its own rows of
// positions and sizes; when a particle appears or ends, the order shifts,
// and a blend of two different particles' rows drew shapes many times too
// large in the in-between picture (seen in World 1-1: dust and splashes as
// flashes over a third of the screen). For such a pair only the camera rows
// are blended, so the draw stays in place in the world and takes the newer
// step's own values. SM3DL_INTERP_WEAK_PAIRS (config/interp_weak_pairs on
// the console): 0 blends every row as before, 1 (default) camera rows only,
// 2 no row at all. With 1 or 2 nothing else of such a pair is blended either
// (fragment uniforms, viewport, blend colour, lights, vertex values).
//
// The effect system's particle program gets the same treatment whatever the
// pair (RecordArrayDraw): smoke in the last castle was paired by identity
// and still drew grey blocks over half the picture.
//
// The same setting covers the 2D layer (HUD, menus, dialogs: programs
// without the scene's projection rows, see VertexUniformBlendAllowed). Its
// draws are paired by order too, and when a menu changes into another one
// the in-between picture showed elements of the new menu with the colour or
// the place of the old one's (a dialog's buttons half way to another place,
// a button white for one picture). With 1 or 2 a 2D draw is shown in the
// in-between picture as the newer step drew it.
std::atomic<int> gWeakPairPolicyOverride{-1};

int ConfiguredWeakPairPolicyValue() {
    static const int policy = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_weak_pairs").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            if (first >= '0' && first <= '2') return first - '0';
        }
        return 1;
#else
        const char* value = std::getenv("SM3DL_INTERP_WEAK_PAIRS");
        return value != nullptr && value[0] >= '0' && value[0] <= '2' ? value[0] - '0' : 1;
#endif
    }();
    return policy;
}

// config/fps60_lead (SM3DL_FPS60_LEAD=1 on the desktop; the comparison
// cycle's "lead" variant and the settings menu turn it): shorter input delay
// with 60 pictures per second. The step picture of a transition (n-1, n) is
// step n itself instead of n-1, and the in-between picture is sampled half a
// step beyond n (alpha 1.5): the matched draws' vertex uniforms (positions,
// camera, bones) are extrapolated; colours, lights, viewports, texture
// scrolling and per-vertex values take step n's values; draws only in n-1
// are left out and draws only in n are drawn as n drew them. A step is shown
// in full one picture earlier (about 33 ms less delay); when something stops
// or turns, the in-between picture overshoots by half a step for one picture.
//
// Half lead (config/fps60_lead containing h; SM3DL_FPS60_LEAD=h; cycle
// variant halflead): both pictures of a pass move half a step later. The
// step slot shows the picture half way from n-1 to n and the in-between slot
// shows step n itself. Nothing is extrapolated, the pictures stay evenly
// spaced, and a step is shown in full one display period (16.7 ms) sooner.
int LeadConfiguredMode() {
    static const int mode = [] {
#if defined(__SWITCH__)
        const std::string leadPath = StarboardCtr::GetTitleIdentity().SwitchConfigPath("fps60_lead");
        if (std::FILE* file = std::fopen(leadPath.c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            // Input latency (fps60_lead) is hidden from Settings since v0.2.1;
            // migrate legacy v0.2.0 "1" (Low) configs back to Balanced (1) so
            // upgraders are not silently trapped in 30 FPS bone/menu extrapolation.
            if (first == '0') return 0;
            if (first == '2') return 2;
            if (first == '1' || first == EOF) {
                std::remove(leadPath.c_str());
            }
            return 1;
        }
        // Half lead by default since 2026-11-29 (the owner asked for more
        // responsive controls): 0 in the file turns it off.
        return 1;
#else
        const char* value = std::getenv("SM3DL_FPS60_LEAD");
        if (value == nullptr || value[0] == '\0') return 1;
        return value[0] == '1' ? 2 : value[0] == 'h' || value[0] == 'H' ? 1 : 0;
#endif
    }();
    return mode;
}
// 0: off, 1: half lead, 2: lead.
int LeadMode() {
    const int configured = LeadConfiguredMode();
    if ((configured == 2) != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kLead)) return 2;
    if ((configured == 1) != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kHalfLead)) return 1;
    return 0;
}
bool LeadEnabled() {
    return LeadMode() == 2;
}
// The largest sample alpha the vertex uniforms take (lead: 1.5).
constexpr float kMaxSampleAlpha = 1.5F;

// The camera's view rows (c90-c92, 0x5A-0x5C) of a frame: those of its first
// draw of the 3D scene (a program that reads the projection rows c86-c89).
using VisualViewRows = std::array<std::array<float, 4>, 3>;
std::optional<VisualViewRows> FrameViewRows(const Sm3dlPicaVisualFrame& frame) {
    for (const auto& draw : frame.Draws) {
        const auto& program = draw.VertexShader.TemporalProgram;
        if (!program || !program->UsesWorldProjectionRows) continue;
        const auto& floats = draw.VertexShader.Uniforms.Floats;
        if (floats.size() < 0x5DU) return std::nullopt;
        return VisualViewRows{floats[0x5AU], floats[0x5BU], floats[0x5CU]};
    }
    return std::nullopt;
}

// Lead: the in-between picture of the transition (n-1, n) lies beyond step
// n by half a step times this factor. It is the share of the camera's last
// motion (n-2 to n-1) that continued in the same direction from n-1 to n:
// 1 at a steady pace or speeding up, less while the camera eases out, 0
// when it just stopped or turned (1 again while it stands still, so the
// models keep their extension). The game's camera eases out when Mario stops,
// so the picture no longer runs past the place where the camera comes to
// rest (the overshoot of full lead). 1 without the history (the first
// transition, a cut) or while the camera starts to move. Desktop
// SM3DL_LEAD_DAMP=0 keeps 1 (the full extrapolation, to compare).
float LeadExtrapolationFactor(const std::optional<VisualViewRows>& before, const std::optional<VisualViewRows>& previous,
                              const std::optional<VisualViewRows>& current) {
#if !defined(__SWITCH__)
    static const bool off = [] {
        const char* value = std::getenv("SM3DL_LEAD_DAMP");
        return value != nullptr && value[0] == '0';
    }();
    if (off) return 1.0F;
#endif
    if (!before || !previous || !current) return 1.0F;
    double dot = 0.0;
    double earlier = 0.0;
    double later = 0.0;
    for (size_t row = 0; row < 3U; ++row) {
        for (size_t component = 0; component < 4U; ++component) {
            const double d1 = static_cast<double>((*previous)[row][component]) - (*before)[row][component];
            const double d2 = static_cast<double>((*current)[row][component]) - (*previous)[row][component];
            if (!std::isfinite(d1) || !std::isfinite(d2)) return 1.0F;
            dot += d1 * d2;
            earlier += d1 * d1;
            later += d2 * d2;
        }
    }
    constexpr double kStill = 1.0e-10;
    // A camera that stands still (fixed-camera stretches) leaves the models
    // their full extension; one that just stopped gets none for that picture.
    if (later <= kStill) return earlier <= kStill ? 1.0F : 0.0F;
    if (earlier <= kStill) return 1.0F;   // starting to move
    return static_cast<float>(std::clamp(dot / earlier, 0.0, 1.0));
}

// The settings menu (sm3dl_native_settings_menu.h) sets the rule while the
// game runs: SetSm3dlPicaVisualWeakPairPolicy.
int WeakPairPolicy() {
    const int chosen = gWeakPairPolicyOverride.load(std::memory_order_relaxed);
    return chosen >= 0 ? chosen : ConfiguredWeakPairPolicyValue();
}

// Detects a 4x4 orthographic projection matrix at uniform rows [firstRow..firstRow+3]
// (standard XYZW: w-row = {0, 0, 0, w > 0} with non-zero finite X/Y scale in rows 0-1;
// or WZYX: w-row = {w > 0, 0, 0, 0} with non-zero finite X/Y scale in columns 2-3).
bool HasOrthographicProjectionAt(const std::array<std::array<float, 4>, 96>& floats,
                                 size_t firstRow) noexcept {
    if (firstRow + 3U >= floats.size()) {
        return false;
    }
    const auto& r0 = floats[firstRow + 0U];
    const auto& r1 = floats[firstRow + 1U];
    const auto& r2 = floats[firstRow + 2U];
    const auto& r3 = floats[firstRow + 3U];
    constexpr float kEpsilon = 1.0e-6F;
    const auto isZero = [](float v) noexcept { return std::abs(v) <= kEpsilon; };
    for (size_t c = 0U; c < 4U; ++c) {
        if (!std::isfinite(r0[c]) || !std::isfinite(r1[c]) ||
            !std::isfinite(r2[c]) || !std::isfinite(r3[c])) {
            return false;
        }
    }
    if (isZero(r3[0]) && isZero(r3[1]) && isZero(r3[2]) && r3[3] > kEpsilon) {
        const float vertical = std::hypot(r0[0], r0[1]) / r3[3];
        const float horizontal = std::hypot(r1[0], r1[1]) / r3[3];
        return vertical > kEpsilon && horizontal > kEpsilon &&
               std::isfinite(vertical) && std::isfinite(horizontal);
    }
    if (r3[0] > kEpsilon && isZero(r3[1]) && isZero(r3[2]) && isZero(r3[3])) {
        const float vertical = std::hypot(r0[3], r0[2]) / r3[0];
        const float horizontal = std::hypot(r1[3], r1[2]) / r3[0];
        return vertical > kEpsilon && horizontal > kEpsilon &&
               std::isfinite(vertical) && std::isfinite(horizontal);
    }
    return false;
}

// Detects a 4x4 perspective projection matrix at uniform rows [firstRow..firstRow+3]
// (standard XYZW: w-row = {0, 0, !=0, 0}; or WZYX: w-row = {*, !=0, 0, 0}).
bool HasPerspectiveProjectionAt(const std::array<std::array<float, 4>, 96>& floats,
                                size_t firstRow) noexcept {
    if (firstRow + 3U >= floats.size()) {
        return false;
    }
    const auto& r0 = floats[firstRow + 0U];
    const auto& r1 = floats[firstRow + 1U];
    const auto& r2 = floats[firstRow + 2U];
    const auto& r3 = floats[firstRow + 3U];
    constexpr float kEpsilon = 1.0e-6F;
    const auto isZero = [](float v) noexcept { return std::abs(v) <= kEpsilon; };
    for (size_t c = 0U; c < 4U; ++c) {
        if (!std::isfinite(r0[c]) || !std::isfinite(r1[c]) ||
            !std::isfinite(r2[c]) || !std::isfinite(r3[c])) {
            return false;
        }
    }
    if (isZero(r3[0]) && isZero(r3[1]) && !isZero(r3[2]) && isZero(r3[3])) {
        const float vertical = std::hypot(r0[0], r0[1]);
        const float horizontal = std::hypot(r1[0], r1[1]);
        return vertical > kEpsilon && horizontal > kEpsilon;
    }
    if (!isZero(r3[1]) && isZero(r3[2]) && isZero(r3[3])) {
        const float vertical = std::hypot(r0[3], r0[2]);
        const float horizontal = std::hypot(r1[3], r1[2]);
        return vertical > kEpsilon && horizontal > kEpsilon;
    }
    return false;
}

struct Dp4CameraUniformRows {
    size_t ProjectionFirstRow = 0U;
    size_t ViewFirstRow = 0U;
    size_t ModelFirstRow = 0U;
    bool HasProjection = false;
    bool HasView = false;
    bool HasModel = false;
};

// Scans a PICA vertex shader for a 4-row DP4 projection matrix
// (c[projRow..projRow+3], consecutive or permuted such as c0,c1,c3,c2) writing
// clip position (or a temporary moved into it) and, if fed by temporary
// registers, the non-indexed 3-row DP4 view matrix (c[viewRow..viewRow+2]) and
// 3-row DP4 model/world matrix (c[modelRow..modelRow+2]) feeding it.
Dp4CameraUniformRows FindDp4CameraUniformRows(const Sm3dlPicaTemporalVertexProgram& program) noexcept {
    Dp4CameraUniformRows result{};
    if (!program.ProgramWords || program.ProgramWords->size() < 4U) {
        return result;
    }
    const uint8_t posReg = program.OutputSemantics[0][0];
    if (posReg >= 16U || program.OutputSemantics[1][0] != posReg ||
        program.OutputSemantics[2][0] != posReg || program.OutputSemantics[3][0] != posReg) {
        return result;
    }
    const auto& words = *program.ProgramWords;
    const auto matchDp4Run = [&](size_t at, uint32_t count, bool checkDest, uint32_t expectedDest,
                                 uint32_t& outDest, uint32_t& outSrc2, size_t& outFirstRow) noexcept -> bool {
        if (at + count > words.size()) {
            return false;
        }
        const uint32_t w0 = words[at];
        if ((w0 >> 26U) != 0x02U || ((w0 >> 19U) & 3U) != 0U) {
            return false;
        }
        const uint32_t dest = (w0 >> 21U) & 0x1FU;
        if (checkDest && dest != expectedDest) {
            return false;
        }
        const uint32_t src2 = (w0 >> 7U) & 0x1FU;
        uint32_t src1s[4]{};
        uint32_t minSrc1 = 0xFFU;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t wi = words[at + i];
            if ((wi >> 26U) != 0x02U || ((wi >> 19U) & 3U) != 0U ||
                ((wi >> 21U) & 0x1FU) != dest || ((wi >> 7U) & 0x1FU) != src2) {
                return false;
            }
            const uint32_t s1 = (wi >> 12U) & 0x7FU;
            if (s1 < 0x20U) {
                return false;
            }
            src1s[i] = s1;
            if (s1 < minSrc1) {
                minSrc1 = s1;
            }
        }
        if (minSrc1 - 0x20U + count > 96U) {
            return false;
        }
        uint32_t mask = 0U;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t off = src1s[i] - minSrc1;
            if (off >= count) {
                return false;
            }
            mask |= (1U << off);
        }
        if (mask != ((1U << count) - 1U)) {
            return false;
        }
        outDest = dest;
        outSrc2 = src2;
        outFirstRow = static_cast<size_t>(minSrc1 - 0x20U);
        return true;
    };
    struct Dp4Run {
        uint32_t Dest = 0U;
        uint32_t Src2 = 0U;
        size_t FirstRow = 0U;
        size_t WordIndex = 0U;
    };
    Dp4Run tempCandidate{};
    bool hasTempCandidate = false;
    Dp4Run projRun{};
    for (size_t at = 0U; at + 4U <= words.size(); ++at) {
        uint32_t dest = 0U;
        uint32_t src2 = 0U;
        size_t firstRow = 0U;
        if (!matchDp4Run(at, 4U, false, 0U, dest, src2, firstRow)) {
            continue;
        }
        if (dest == posReg) {
            projRun = {dest, src2, firstRow, at};
            result.ProjectionFirstRow = firstRow;
            result.HasProjection = true;
            break;
        }
        if (dest >= 0x10U && !hasTempCandidate) {
            tempCandidate = {dest, src2, firstRow, at};
            hasTempCandidate = true;
        }
    }
    if (!result.HasProjection && hasTempCandidate) {
        for (const uint32_t w : words) {
            if ((w >> 26U) == 0x13U && ((w >> 21U) & 0x1FU) == posReg &&
                ((w >> 12U) & 0x7FU) == tempCandidate.Dest) {
                projRun = tempCandidate;
                result.ProjectionFirstRow = tempCandidate.FirstRow;
                result.HasProjection = true;
                break;
            }
        }
    }
    if (!result.HasProjection || projRun.Src2 < 0x10U) {
        return result;
    }
    // Look for a non-indexed 3-row DP4 view/modelview chain writing projRun.Src2.
    Dp4Run viewRun{};
    const size_t scanLimit = projRun.WordIndex;
    for (size_t at = 0U; at + 3U <= scanLimit; ++at) {
        uint32_t dest = 0U;
        uint32_t src2 = 0U;
        size_t firstRow = 0U;
        if (matchDp4Run(at, 3U, true, projRun.Src2, dest, src2, firstRow)) {
            viewRun = {dest, src2, firstRow, at};
            result.ViewFirstRow = firstRow;
            result.HasView = true;
            break;
        }
    }
    if (result.HasView && viewRun.Src2 >= 0x10U) {
        // Look for a non-indexed 3-row DP4 model/world matrix writing viewRun.Src2.
        for (size_t at = 0U; at + 3U <= viewRun.WordIndex; ++at) {
            uint32_t dest = 0U;
            uint32_t src2 = 0U;
            size_t firstRow = 0U;
            if (matchDp4Run(at, 3U, true, viewRun.Src2, dest, src2, firstRow)) {
                result.ModelFirstRow = firstRow;
                result.HasModel = true;
                break;
            }
        }
    }
    return result;
}

std::optional<size_t> FindDp4ProjectionFirstRow(const Sm3dlPicaTemporalVertexProgram& program) noexcept {
    const Dp4CameraUniformRows rows = FindDp4CameraUniformRows(program);
    return rows.HasProjection ? std::optional<size_t>(rows.ProjectionFirstRow) : std::nullopt;
}

// Detects a depthless 2D orthographic / UI overlay draw on titles that do not
// use the NW4C c86..c92 view-matrix convention (UseNw4cViewMatrixUniforms ==
// false). Treating these 2D ortho/HUD draws as flat prevents 60 Hz visual
// interpolation from linearly half-blending discrete sprite-sheet UV jumps
// (e.g. scrolling clock digits, timers, counters, action verb tiles) across
// adjacent glyphs, while leaving all 3D perspective camera/world/character
// draws and depth-tested 2.5D orthographic world draws at full 60 FPS.
bool NonNw4cFlatOrthoDraw(const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    if (current.CompositionDomain == Sm3dlPicaCompositionDomain::Ui ||
        current.Composition.Layer == Sm3dlPicaCompositionLayer::Ui) {
        return true;
    }
    if (current.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
        current.Composition.Layer == Sm3dlPicaCompositionLayer::TransparentWorld ||
        current.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere) {
        return false;
    }
    const auto& om = current.State.OutputMerger;
    if (om.ColorWriteMask == 0U || om.Stencil.Enabled) {
        return false;
    }
    // PICA reg 0x107 with depth_test=0 and leftover depth_write=1 decodes as
    // TestEnabled=true with Compare=Always; only Compare != Always is an
    // active 3D / 2.5D depth test.
    const bool effectiveDepthTest =
        om.Depth.TestEnabled && om.Depth.Compare != Sm3dlPicaCompareFunction::Always;
    if (effectiveDepthTest) {
        return false;
    }
    if (current.State.Framebuffer.Width < 240U || current.State.Framebuffer.Height < 320U) {
        return false;
    }
    // Native-aspect 2D HUD / UI / dialogue / lifted-lower canvas tagged by
    // CtrWidescreenFilter (always orthographic or pass-through 2D NDC).
    if (current.State.Viewport.WidePlacement == 2U) {
        return true;
    }
    const auto& floats = current.VertexShader.Uniforms.Floats;
    if (current.VertexShader.TemporalProgram &&
        current.VertexShader.TemporalProgram->Hooks.Transform.Available()) {
        const size_t projRow = current.VertexShader.TemporalProgram->Hooks.Transform.ProjectionFirstUniform;
        if (HasPerspectiveProjectionAt(floats, projRow)) {
            return false;
        }
        if (HasOrthographicProjectionAt(floats, projRow)) {
            return true;
        }
    }
    // Check common projection slots (rejecting perspective before probing
    // fallback slots so a 3x4 modelview at c4..c6 plus constant c7 is never
    // mistaken for an orthographic matrix when c0..c3 is perspective).
    if (HasPerspectiveProjectionAt(floats, 0U)) {
        return false;
    }
    if (HasOrthographicProjectionAt(floats, 0U)) {
        return true;
    }
    if (HasPerspectiveProjectionAt(floats, 4U)) {
        return false;
    }
    if (HasOrthographicProjectionAt(floats, 4U)) {
        return true;
    }
    if (HasPerspectiveProjectionAt(floats, 86U)) {
        return false;
    }
    if (HasOrthographicProjectionAt(floats, 86U)) {
        return true;
    }
    if (current.VertexShader.TemporalProgram) {
        if (const auto projRow = FindDp4ProjectionFirstRow(*current.VertexShader.TemporalProgram)) {
            if (HasPerspectiveProjectionAt(floats, *projRow)) {
                return false;
            }
            if (HasOrthographicProjectionAt(floats, *projRow)) {
                return true;
            }
        }
    }
    return false;
}

// A draw of the 2D layer: on NW4C titles (UseNw4cViewMatrixUniforms == true)
// any program without world projection rows; on non-NW4C titles any depthless
// 2D orthographic / UI draw (NonNw4cFlatOrthoDraw).
bool FlatLayerDraw(const Sm3dlPicaVulkanDrawPlan& current) {
    if (gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) {
        return current.VertexShader.TemporalProgram &&
               !current.VertexShader.TemporalProgram->UsesWorldProjectionRows;
    }
    return NonNw4cFlatOrthoDraw(current);
}

bool DrawExecutesIndexedReads(const Sm3dlPicaVulkanDrawPlan& draw);

// A draw of the 3D scene whose vertices carry almost nothing themselves (at
// most three inputs) and read their data from uniform rows through an index:
// the effect system's particle program (2 inputs: every particle of a batch
// has its rows of position, size and colour in the uniform array). Which
// particle a row belongs to changes whenever a particle starts or ends, also
// when the draw itself is the same one in both steps, so its rows are never
// blended. Narrow to draws whose reachable shader path under the current
// BooleanMask actually executes indexed uniform reads so untextured/flat
// rigid models on the shared NW4C uber-shader (<=3 attrs, skinning off) are
// not mistaken for particle batches and stepped at 30 FPS.
bool RecordArrayDraw(const Sm3dlPicaVulkanDrawPlan& current) {
    const auto& program = current.VertexShader.TemporalProgram;
    return gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) && program &&
           program->UsesWorldProjectionRows && program->UsesAddressRegister &&
           current.State.VertexInput.AttributeCount <= 3U &&
           DrawExecutesIndexedReads(current);
}

// config/interp_particles (SM3DL_INTERP_PARTICLES=1 on the desktop): a
// particle batch blends its rows again when it is the same batch in both
// steps: matched by identity (not by order), the same vertex count, and every
// uniform outside the camera rows changed by at most a quarter of its size.
// A particle that starts or ends shifts the rows of the ones after it, which
// changes them far more than that; then the batch keeps the weak rule.
bool ParticleBlendConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_particles").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return false;
#else
        const char* value = std::getenv("SM3DL_INTERP_PARTICLES");
        return value != nullptr && value[0] == '1';
#endif
    }();
    return enabled;
}
// The comparison cycle's and the settings menu's bit kParticles flips it.
bool ParticleBlendEnabled() {
    return ParticleBlendConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kParticles);
}

bool SameParticleBatch(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current) {
    if (previous.VertexCount != current.VertexCount || previous.Indexed != current.Indexed) return false;
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    for (size_t row = 0; row < before.size() && row < after.size(); ++row) {
        if (row >= 0x56U && row <= 0x5CU) continue;
        for (size_t component = 0; component < 4U; ++component) {
            const float a = before[row][component];
            const float b = after[row][component];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                if (std::memcmp(&a, &b, sizeof(float)) != 0) return false;
                continue;
            }
            const float scale = std::max({1.0F, std::fabs(a), std::fabs(b)});
            if (std::fabs(b - a) > 0.25F * scale) return false;
        }
    }
    return true;
}

// Desktop: SM3DL_INTERP_PARTICLES_LOG=1 prints, every 20,000 analysed
// particle pairs, how many blended their own rows.
void CountParticlePair(bool blended) {
#if !defined(__SWITCH__)
    static const bool log = [] {
        const char* value = std::getenv("SM3DL_INTERP_PARTICLES_LOG");
        return value != nullptr && value[0] == '1';
    }();
    if (!log) return;
    static std::atomic<uint64_t> pairs{0};
    static std::atomic<uint64_t> blends{0};
    if (blended) blends.fetch_add(1, std::memory_order_relaxed);
    const uint64_t count = pairs.fetch_add(1, std::memory_order_relaxed) + 1U;
    if (count % 20000U == 0U) {
        std::fprintf(stderr, "SM3DL_INTERP_PARTICLES pairs=%llu blended=%llu\n",
                     static_cast<unsigned long long>(count),
                     static_cast<unsigned long long>(blends.load(std::memory_order_relaxed)));
    }
#else
    (void)blended;
#endif
}

enum class VisualDrawMatchKind : uint8_t;
bool StrictMatchKind(VisualDrawMatchKind kind);

// A particle draw that keeps the weak rule (RecordArrayDraw, unless the
// particle blend of config/interp_particles recognises the same batch).
bool WeakParticleDraw(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
                      VisualDrawMatchKind kind) {
    if (!RecordArrayDraw(current)) return false;
    return !(ParticleBlendEnabled() && StrictMatchKind(kind) && SameParticleBatch(previous, current));
}

// A draw that tests the stencil buffer: on this title the shadow volumes
// (two draws per volume, one adding and one removing a stencil mark; what
// they leave marked is darkened) and the passes that read the marks. The
// two draws of a volume have the same structure and were paired with the
// previous step's draws independently, so in the in-between picture they
// could get different shapes: the marks no longer cancelled and a shadow
// lost most of its area for that picture (Mario's shadow on a wall, start
// of World 3-2: 1,110 darkened pixels in a game picture, 144 in the
// in-between picture). They take the newer step's values, camera rows
// blended, like the other cases of WeakPairPolicy, when config/interp_stencil
// is off or the draw is not paired by identity (WeakStencilDraw).
bool StencilDraw(const Sm3dlPicaVulkanDrawPlan& current) {
    return gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) && current.State.OutputMerger.Stencil.Enabled;
}
bool IsStencilWriteDraw(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    const auto& s = draw.State.OutputMerger.Stencil;
    if (!s.Enabled || s.WriteMask == 0U) return false;
    return !(s.Fail == Sm3dlPicaStencilAction::Keep &&
             s.DepthFail == Sm3dlPicaStencilAction::Keep &&
             s.Pass == Sm3dlPicaStencilAction::Keep);
}
bool IsStencilShadowVolumeWriteDraw(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    return IsStencilWriteDraw(draw) &&
           draw.State.OutputMerger.ColorWriteMask == 0U &&
           !draw.State.OutputMerger.Depth.WriteEnabled;
}
bool AreCoupledStencilVolumePair(const Sm3dlPicaVulkanDrawPlan& a,
                                 const Sm3dlPicaVulkanDrawPlan& b);
bool StencilBlendEnabled();
// A stencil draw that keeps the weak rule: with config/interp_stencil on
// (the default) only when it is not paired by identity.
//
// Why the default changed (2026-11-29): with the weak rule a shadow takes
// the newer step's rows and only the camera rows are blended, while the
// model it belongs to is blended, so in every in-between picture the shadow
// was half a step ahead of Mario. On the world maps (Mario's shadow is drawn
// with stencil there) that was 14 pixels at 640x360 on every in-between
// picture while he walked (World 8 map: 230 of 261 pictures flagged by
// port/flicker-scan.py, 5 with the shadow blended). What blending costs: a
// shadow that the game changes in shape for one step (the streak up a wall
// at the top of a jump in World 3-2) is shown for one picture instead of
// two, and the in-between picture next to it shows the blend of the two
// shapes (a smaller patch for one sixtieth of a second).
bool WeakStencilDraw(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
                     VisualDrawMatchKind kind) {
    (void)previous;
    if (!StencilDraw(current)) return false;
    return !(StencilBlendEnabled() && StrictMatchKind(kind));
}

// config/interp_stencil (desktop SM3DL_INTERP_STENCIL): on unless it
// starts with 0. The comparison cycle's and the settings menu's bit
// kStencil flips it.
bool StencilBlendConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_stencil").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_STENCIL");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}
bool StencilBlendEnabled() {
    return StencilBlendConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kStencil);
}

bool PerVertexBlendAllowed(const Sm3dlPicaVulkanDrawPlan& current) {
    static const bool off = [] {
        const char* value = std::getenv("SM3DL_INTERP_NO_PER_VERTEX");
        return value != nullptr && value[0] == '1';
    }();
    if (off) return false;
    if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) {
        return !NonNw4cFlatOrthoDraw(current) &&
               (!current.VertexShader.TemporalProgram ||
                !current.VertexShader.TemporalProgram->ProgramWords ||
                current.VertexShader.TemporalProgram->Hooks.Transform.Available());
    }
    return current.VertexShader.TemporalProgram &&
           current.VertexShader.TemporalProgram->Hooks.Transform.Available();
}

// Float uniforms of a draw may be blended between two game steps. Titles of
// the generic profile: only for a program of the 3D scene (it uses the
// projection rows c86-c89). Non-NW4C titles: skip depthless 2D orthographic /
// UI draws so sprite-sheet UV scrolls (digits, timers, counters, verb tiles)
// never half-blend across adjacent glyphs in the in-between frame.
bool VertexUniformBlendAllowed(const Sm3dlPicaVulkanDrawPlan& current) {
    if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) {
        return !NonNw4cFlatOrthoDraw(current);
    }
    return !current.VertexShader.TemporalProgram ||
           current.VertexShader.TemporalProgram->UsesWorldProjectionRows;
}

// config/interp_flat (SM3DL_INTERP_FLAT on the desktop; the single-screen
// composer reads the same switch): a draw of the 2D layer paired strictly
// (not by order) blends the rows its clip position is computed from
// (FlatPositionRows), so menus, the HUD and the placed pieces of the lower
// screen move 60 times a second. Its other rows (a glyph's rectangle in the
// font texture, colours, indices) keep the newer step's values: blending
// those drew digits from between two glyphs.
bool FlatPositionBlendConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_flat").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_FLAT");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}

// The rows to blend for a pair of 2D layer draws, from the row facts the
// single-screen composer measured on the CPU for each
// (Sm3dlPicaDecodedDrawState::FlatRows): the rows the program read whose
// values changed between the two steps and that feed only the clip position
// (a pane's matrix). Other changed rows keep the newer step's values: a
// glyph's rectangle or a colour changes at the in-between picture, and the
// piece still moves with the pieces around it (text paired with another
// chunk of the same text box moved with the box). Nothing is blended when a
// changed row is an index or a branch condition (the draw reads other rows),
// or when the two draws differ in vertex program, vertex data or the rows
// they read.
bool FlatBlendEnabled() {
    // The comparison cycle's and the settings menu's bit kFlat flips it.
    return FlatPositionBlendConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kFlat);
}

// The most the canvas shift of one 2D draw may change in a step for the two
// to still be one element in motion. The anchors are a whole unit apart
// (-1 left, 0 centre, +1 right), so a draw paired with one of another anchor
// is far outside this; an eased glide between two anchors (the Course Clear
// tally moving the timer and the coin counter to the centre) moves up to ~0.35
// of it per step at peak ease velocity while keeping the same sign.
constexpr float kMaximumGlideCanvasShiftStep = 0.45F;

bool CompatibleFlatWidePlacement(const Sm3dlPicaViewportState& previous,
                                 const Sm3dlPicaViewportState& current) noexcept {
    const float canvasShiftStep = std::fabs(previous.WideCanvasShift - current.WideCanvasShift);
    const bool sameCanvasShift = canvasShiftStep <= 1.0e-3F;
    const bool activelyGliding =
        !sameCanvasShift &&
        previous.WidePlacement == current.WidePlacement &&
        canvasShiftStep <= kMaximumGlideCanvasShiftStep &&
        (previous.WideCanvasShift * current.WideCanvasShift) >= -1.0e-3F;
    if (!sameCanvasShift && !activelyGliding) {
        return false;
    }
    // Refuse cross-pairing 2D draws rendered through disjoint viewports (e.g.
    // an unmoved full-screen glyph vs a compact relocated HUD counter, or left
    // vs right HUD anchors when WideCanvasShift is 0). During an active HUD
    // glide (Course Clear coin/timer tally), the compact coin counter changes
    // scale from 0.435..0.58 to 1.0 while crossing to the centre, moving up to
    // ~63 px in rotated CornerY and ~34 px in HalfHeight at the peak 30 Hz
    // ease step.
    const int maxCornerX = activelyGliding ? 48 : 32;
    const int maxCornerY = activelyGliding ? 80 : 32;
    const float maxHalfWidth = activelyGliding ? 40.0F : 24.0F;
    const float maxHalfHeight = activelyGliding ? 56.0F : 24.0F;
    if (std::abs(static_cast<int>(previous.CornerX) - static_cast<int>(current.CornerX)) > maxCornerX ||
        std::abs(static_cast<int>(previous.CornerY) - static_cast<int>(current.CornerY)) > maxCornerY ||
        std::fabs(previous.HalfWidth - current.HalfWidth) > maxHalfWidth ||
        std::fabs(previous.HalfHeight - current.HalfHeight) > maxHalfHeight) {
        return false;
    }
    if (previous.WidePlacement == current.WidePlacement) {
        return true;
    }
    // Centered fullscreen wipes/irises cross between stretched (1U, >=398 px)
    // and centered (2U, <398 px) with zero canvas shift as they shrink/expand.
    const bool stretchCenteredCrossover =
        (previous.WidePlacement == 1U && current.WidePlacement == 2U) ||
        (previous.WidePlacement == 2U && current.WidePlacement == 1U);
    return stretchCenteredCrossover &&
           std::fabs(previous.WideCanvasShift) <= 1.0e-3F &&
           std::fabs(current.WideCanvasShift) <= 1.0e-3F;
}

bool FlatSameGeometry(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current) {
    if (previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.VertexCount != current.VertexCount || previous.BaseVertex != current.BaseVertex ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        !CompatibleFlatWidePlacement(previous.State.Viewport, current.State.Viewport)) {
        return false;
    }
    const auto sameBytes = [](std::span<const uint8_t> a, std::span<const uint8_t> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
    };
    if (!sameBytes(previous.ResolvedIndexBytes(), current.ResolvedIndexBytes())) return false;
    for (size_t index = 0; index < current.VertexBindings.size(); ++index) {
        if (!sameBytes(previous.VertexBindings[index].ResolvedBytes(), current.VertexBindings[index].ResolvedBytes()))
            return false;
    }
    return true;
}

// Recognises 2D flat-layer draws (e.g. nw::lyt fade quads / UI panels) whose
// positions, UVs, and indices are byte-identical, and ONLY PerInstance fixed
// attributes (DefaultAttributes alpha/tint) or non-position 4-component vertex
// color attributes changed. Allows smooth 60 FPS UI fades without ever blending
// UV/glyph swaps.
bool FlatColorOnlyVertexDiff(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
                             bool* outPerInstanceDiff = nullptr, bool* outPerVertexColorDiff = nullptr) {
    if (outPerInstanceDiff != nullptr) *outPerInstanceDiff = false;
    if (outPerVertexColorDiff != nullptr) *outPerVertexColorDiff = false;
    if (previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.VertexCount != current.VertexCount || previous.BaseVertex != current.BaseVertex ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        previous.VertexAttributes.size() != current.VertexAttributes.size() ||
        !CompatibleFlatWidePlacement(previous.State.Viewport, current.State.Viewport)) {
        return false;
    }
    const auto sameBytes = [](std::span<const uint8_t> a, std::span<const uint8_t> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
    };
    if (!sameBytes(previous.ResolvedIndexBytes(), current.ResolvedIndexBytes())) return false;
    bool perInstanceDiff = false;
    bool perVertexDiff = false;
    for (size_t idx = 0; idx < current.VertexBindings.size(); ++idx) {
        const auto& left = previous.VertexBindings[idx];
        const auto& right = current.VertexBindings[idx];
        if (left.Binding != right.Binding || left.InputRate != right.InputRate ||
            left.ByteStride != right.ByteStride) {
            return false;
        }
        const auto leftBytes = left.ResolvedBytes();
        const auto rightBytes = right.ResolvedBytes();
        if (leftBytes.size() != rightBytes.size()) return false;
        if (!sameBytes(leftBytes, rightBytes)) {
            if (right.InputRate == Sm3dlPicaVertexInputRate::PerInstance) {
                perInstanceDiff = true;
            } else {
                perVertexDiff = true;
            }
        }
    }
    if (!perInstanceDiff && !perVertexDiff) return false;
    if (perVertexDiff) {
        bool anyColorAttrDiff = false;
        for (size_t i = 0; i < current.VertexAttributes.size(); ++i) {
            const auto& la = previous.VertexAttributes[i];
            const auto& ra = current.VertexAttributes[i];
            if (la.Location != ra.Location || la.Binding != ra.Binding || la.Format != ra.Format ||
                la.ComponentCount != ra.ComponentCount || la.ByteOffset != ra.ByteOffset) {
                return false;
            }
            const Sm3dlPicaVulkanVertexBinding* left = nullptr;
            const Sm3dlPicaVulkanVertexBinding* right = nullptr;
            for (size_t b = 0; b < current.VertexBindings.size(); ++b) {
                if (current.VertexBindings[b].Binding == ra.Binding) {
                    left = &previous.VertexBindings[b];
                    right = &current.VertexBindings[b];
                    break;
                }
            }
            if (left == nullptr || right == nullptr || left->InputRate != Sm3dlPicaVertexInputRate::PerVertex) {
                continue;
            }
            const size_t compBytes =
                (ra.Format == Sm3dlPicaVertexFormat::Float)
                    ? 4U
                    : ((ra.Format == Sm3dlPicaVertexFormat::SignedShort) ? 2U : 1U);
            const size_t attrBytes = compBytes * ra.ComponentCount;
            const auto leftBytes = left->ResolvedBytes();
            const auto rightBytes = right->ResolvedBytes();
            if (left->ByteStride == 0U || ra.ByteOffset > left->ByteStride ||
                attrBytes > left->ByteStride - ra.ByteOffset) {
                return false;
            }
            bool attrDiff = false;
            for (size_t off = ra.ByteOffset; off + attrBytes <= leftBytes.size(); off += left->ByteStride) {
                if (std::memcmp(leftBytes.data() + off, rightBytes.data() + off, attrBytes) != 0) {
                    attrDiff = true;
                    break;
                }
            }
            if (!attrDiff) continue;
            // Only allow non-position 4-component color attributes (RGBA8 / float4).
            // Position (Location 0) and 2D UVs (ComponentCount <= 2) must stay byte-identical.
            if (ra.Location == 0U || ra.ComponentCount != 4U) {
                return false;
            }
            anyColorAttrDiff = true;
        }
        if (!anyColorAttrDiff) return false;
    }
    if (outPerInstanceDiff != nullptr) *outPerInstanceDiff = perInstanceDiff;
    if (outPerVertexColorDiff != nullptr) *outPerVertexColorDiff = perVertexDiff;
    return true;
}

bool FlatSameGeometryOrColorOnly(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current) {
    return FlatSameGeometry(previous, current) || FlatColorOnlyVertexDiff(previous, current);
}

bool IsPictureFont20Texture(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    for (const auto& tex : draw.Textures) {
        if (!tex.State.Enabled) continue;
        const uint32_t w = tex.State.Width;
        const uint32_t h = tex.State.Height;
        if (w == 32U && h == 256U) {
            return true;
        }
    }
    return false;
}

bool IsHudFontSheetTexture(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    for (const auto& tex : draw.Textures) {
        if (!tex.State.Enabled) continue;
        const uint32_t w = tex.State.Width;
        const uint32_t h = tex.State.Height;
        if ((w == 32U && h == 256U) || (w == 256U && h == 32U) ||
            (w == 64U && h == 64U) || (w == 64U && h == 128U) ||
            (w == 128U && h == 64U) || (w == 256U && h == 64U) ||
            (w == 64U && h == 256U) || (w == 128U && h == 128U) ||
            (w == 256U && h == 128U) || (w == 128U && h == 256U) ||
            (w == 256U && h == 256U)) {
            return true;
        }
    }
    return false;
}

bool IsOnly128x128Texture(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    bool sawEnabled = false;
    for (const auto& tex : draw.Textures) {
        if (!tex.State.Enabled) continue;
        sawEnabled = true;
        if (tex.State.Width != 128U || tex.State.Height != 128U) {
            return false;
        }
    }
    return sawEnabled;
}

bool HasFlatBasisScaleChange(const Sm3dlPicaVulkanDrawPlan& previous,
                             const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    const auto& before = previous.State.FlatRows;
    const auto& after = current.State.FlatRows;
    if (!before.Known || !after.Known || before.Read != after.Read) {
        return false;
    }
    const auto& from = previous.VertexShader.Uniforms.Floats;
    const auto& to = current.VertexShader.Uniforms.Floats;
    const auto isFiniteBits = [](float v) noexcept {
        uint32_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits & 0x7F800000U) != 0x7F800000U;
    };
    for (size_t row = 0; row < 96U && row < to.size() && row < from.size(); ++row) {
        const uint64_t bit = uint64_t{1} << (row % 64U);
        const size_t word = row / 64U;
        if ((after.Read[word] & bit) == 0U) continue;
        if ((before.PositionOnly[word] & after.PositionOnly[word] & bit) == 0U) continue;
        if (std::memcmp(from[row].data(), to[row].data(), sizeof(to[row])) == 0) continue;
        const bool wzyxLayoutRow =
            row >= 32U && ((before.IndexedRead[word] & after.IndexedRead[word] & bit) != 0U);
        const size_t transComp = wzyxLayoutRow ? 0U : 3U;
        float sqFrom = 0.0F;
        float sqTo = 0.0F;
        for (size_t c = 0U; c < 4U; ++c) {
            if (c == transComp) continue;
            if (!isFiniteBits(from[row][c]) || !isFiniteBits(to[row][c])) continue;
            sqFrom += from[row][c] * from[row][c];
            sqTo += to[row][c] * to[row][c];
        }
        const float bFrom = std::sqrt(sqFrom);
        const float bTo = std::sqrt(sqTo);
        const float bMax = std::max(bFrom, bTo);
        if (bMax > 1.0e-5F && std::fabs(bTo - bFrom) > 0.01F * bMax) {
            return true;
        }
    }
    return false;
}

bool IsCentered128x128UniformWipe(const Sm3dlPicaVulkanDrawPlan& previous,
                                  const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    return current.VertexCount <= 12U &&
           !IsPictureFont20Texture(current) &&
           IsOnly128x128Texture(current) &&
           std::fabs(previous.State.Viewport.WideCanvasShift) <= 1.0e-3F &&
           std::fabs(current.State.Viewport.WideCanvasShift) <= 1.0e-3F &&
           FlatSameGeometry(previous, current) &&
           HasFlatBasisScaleChange(previous, current);
}

bool FlatPositionRows(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
                      std::array<uint64_t, 2>& rows, bool strictUnique = false,
                      bool allowPositionPerVertex = false,
                      bool* outRejected = nullptr,
                      bool equalCardinality = false) {
    rows = {};
    if (outRejected != nullptr) *outRejected = false;
    const auto reject = [&]() noexcept {
        rows = {};
        if (outRejected != nullptr) *outRejected = true;
        return false;
    };
    if (!FlatBlendEnabled()) return false;
    const auto& before = previous.State.FlatRows;
    const auto& after = current.State.FlatRows;
    if (!before.Known || !after.Known || before.Read != after.Read) {
        return false;
    }
    if (!allowPositionPerVertex && !FlatSameGeometryOrColorOnly(previous, current)) {
        return false;
    }
    const auto& from = previous.VertexShader.Uniforms.Floats;
    const auto& to = current.VertexShader.Uniforms.Floats;
    // Detect whether a centered unique 2D draw (e.g. an iris circular mask quad)
    // is actively scaling its position basis rows so it keeps the 260-unit step
    // allowance even after shrinking below the 398 px WidePlacement 1U->2U boundary,
    // while HUD/font sheets stay strictly guarded on cardinality/glyph changes.
    const bool anyBasisChange = HasFlatBasisScaleChange(previous, current);
    const bool wideStretch =
        previous.State.Viewport.WidePlacement == 1U ||
        current.State.Viewport.WidePlacement == 1U;
    const bool centeredScalingOrPerVertex =
        std::fabs(previous.State.Viewport.WideCanvasShift) <= 1.0e-3F &&
        std::fabs(current.State.Viewport.WideCanvasShift) <= 1.0e-3F &&
        (allowPositionPerVertex || anyBasisChange);
    const bool isPictureFont20 = IsPictureFont20Texture(current);
    const bool isHudFontSheet = IsHudFontSheetTexture(current);
    const bool is128x128Wipe =
        !isPictureFont20 && IsOnly128x128Texture(current) &&
        (allowPositionPerVertex ||
         (anyBasisChange && current.VertexCount <= 12U &&
          std::fabs(previous.State.Viewport.WideCanvasShift) <= 1.0e-3F &&
          std::fabs(current.State.Viewport.WideCanvasShift) <= 1.0e-3F));
    // Restrict the 260-unit relaxation to untextured draws, non-font wipe
    // textures (e.g. 8x8 MyBase), or centered 128x128 wipe rings (per-vertex
    // or actively uniform-scaled quads <=12 verts). Equal-cardinality UI groups
    // with identical UVs/geometry (StageStartInfo, FileSelect, PhotoAlbum) can
    // slide smoothly up to 80 native px/step; cardinality shifts or glyph swaps
    // stay strictly bounded at 24/48 units so cross-paired counters never fly.
    const bool allowWideStepRelaxation =
        current.Textures.empty() || !isHudFontSheet || is128x128Wipe;
    const float strictBaseStep = isHudFontSheet ? 24.0F : 48.0F;
    // Full-screen MOVA-indexed layout slides (e.g. StageStartInfo Mario x N,
    // Star Medals, WORLD 1-1 banner, FileSelect, Pause) move up to ~110 native
    // px/step at peak ease velocity while keeping identical cardinality/UVs and
    // zero basis distortion; relocated HUD counters (WidePlacement=2) keep the
    // strict 24 px guard.
    const bool fullScreenLayoutSlide =
        equalCardinality && wideStretch &&
        (before.IndexedRead[0] != 0U || before.IndexedRead[1] != 0U) &&
        before.IndexedRead == after.IndexedRead;
    const float maxFlatStep =
        (strictUnique && allowWideStepRelaxation && (wideStretch || centeredScalingOrPerVertex))
            ? 260.0F
            : (fullScreenLayoutSlide
                   ? 140.0F
                   : ((equalCardinality && !isPictureFont20) ? 72.0F : strictBaseStep));
    float transJumpSq = 0.0F;
    float wzyxMaxStepXSq = 0.0F;
    float wzyxMaxStepYSq = 0.0F;
    bool otherRowsChanged = false;
    bool pictureFontBasisChanged = false;
    for (size_t row = 0; row < 96U && row < to.size(); ++row) {
        const uint64_t bit = uint64_t{1} << (row % 64U);
        const size_t word = row / 64U;
        if ((after.Read[word] & bit) == 0U) continue;
        if (std::memcmp(from[row].data(), to[row].data(), sizeof(to[row])) == 0) continue;
        if (((before.Discrete[word] | after.Discrete[word]) & bit) != 0U) {
            if (before.ComponentMasksKnown && after.ComponentMasksKnown) {
                const uint8_t dMask = static_cast<uint8_t>(
                    (before.DiscreteComponentMasks[row] | after.DiscreteComponentMasks[row]) & 0x0FU);
                const uint8_t cMask = static_cast<uint8_t>(
                    (before.DiscreteComponentMasks[row] & after.DiscreteComponentMasks[row]) >> 4U);
                bool anyDiscreteChanged = false;
                bool allChangedAreColor = true;
                for (size_t c = 0U; c < 4U; ++c) {
                    uint32_t lb = 0U, rb = 0U;
                    std::memcpy(&lb, &from[row][c], 4U);
                    std::memcpy(&rb, &to[row][c], 4U);
                    if (lb == rb) continue;
                    if (!std::isfinite(from[row][c]) || !std::isfinite(to[row][c])) {
                        return reject();
                    }
                    if ((dMask & (1U << c)) != 0U) {
                        anyDiscreteChanged = true;
                        break;
                    }
                    if ((cMask & (1U << c)) == 0U ||
                        from[row][c] < 0.0F || from[row][c] > 1.0F ||
                        to[row][c] < 0.0F || to[row][c] > 1.0F) {
                        allChangedAreColor = false;
                    }
                }
                if (anyDiscreteChanged) {
                    return reject();
                }
                if (allChangedAreColor) {
                    rows[word] |= bit;
                    continue;
                }
                otherRowsChanged = true;
                continue;
            }
            return reject();
        }
        if ((before.PositionOnly[word] & after.PositionOnly[word] & bit) != 0U) {
            // Guard against large single-step jumps on 2D position rows when
            // identical layout/font quads (such as timer and coin counter
            // digits) shift ordinals and cross-pair across separate HUD pieces.
            // MOVA-indexed nw::lyt pane rows (c32..c95) store PICA WZYX order
            // [t, m2, m1, m0] with translation in component 0 and basis in 1..3.
            const bool wzyxLayoutRow =
                row >= 32U && ((before.IndexedRead[word] & after.IndexedRead[word] & bit) != 0U);
            const size_t transComp = wzyxLayoutRow ? 0U : 3U;
            float basisSqFrom = 0.0F;
            float basisSqTo = 0.0F;
            float basisDot = 0.0F;
            float basisDeltaSq = 0.0F;
            for (size_t c = 0U; c < 4U; ++c) {
                if (!std::isfinite(from[row][c]) || !std::isfinite(to[row][c])) {
                    return reject();
                }
                if (c != transComp) {
                    basisSqFrom += from[row][c] * from[row][c];
                    basisSqTo += to[row][c] * to[row][c];
                    basisDot += from[row][c] * to[row][c];
                    const float bd = to[row][c] - from[row][c];
                    basisDeltaSq += bd * bd;
                }
            }
            // Reject orientation/mirror flips (such as WipeCurtain flipping +scale
            // to -scale before wiping out): linear row blending passes through
            // zero at alpha=0.5, collapsing the quad for 1 frame.
            if (basisSqFrom > 1.0e-10F && basisSqTo > 1.0e-10F && basisDot < 0.0F) {
                return reject();
            }
            const float basis = std::sqrt(std::max(basisSqFrom, basisSqTo));
            if (isPictureFont20 && basis > 1.0e-5F) {
                if (basisDeltaSq > (0.12F * basis) * (0.12F * basis)) {
                    return reject();
                }
                if (basisDeltaSq > (0.02F * basis) * (0.02F * basis)) {
                    pictureFontBasisChanged = true;
                }
            }
            const bool clipScaled = basis > 1.0e-5F && basis < 0.05F;
            const bool ndcUnitQuad =
                !clipScaled && basis >= 0.05F && basis < 0.25F &&
                std::fabs(from[row][transComp]) <= 2.5F && std::fabs(to[row][transComp]) <= 2.5F;
            // When a wipe/iris scales toward zero, prevent dividing clip-space
            // translation deltas by a tiny shrinking scale factor.
            const float denom = (clipScaled && anyBasisChange) ? std::max(basis, 0.004F) : basis;
            const float dTrans = std::fabs(to[row][transComp] - from[row][transComp]);
            const float stepUnits =
                clipScaled
                    ? (isHudFontSheet ? std::max(dTrans / denom, dTrans * 200.0F) : (dTrans / denom))
                    : (ndcUnitQuad ? (dTrans * 200.0F) : dTrans);
            if (stepUnits > maxFlatStep) {
                return reject();
            }
            if (wzyxLayoutRow) {
                const size_t paneRow = (row - 32U) % 3U;
                const float sq = stepUnits * stepUnits;
                if (paneRow == 0U) {
                    if (sq > wzyxMaxStepXSq) wzyxMaxStepXSq = sq;
                } else {
                    if (sq > wzyxMaxStepYSq) wzyxMaxStepYSq = sq;
                }
            } else {
                transJumpSq += stepUnits * stepUnits;
            }
            rows[word] |= bit;
        } else if ((before.ColorOnly[word] & after.ColorOnly[word] & bit) != 0U) {
            for (size_t c = 0U; c < 4U; ++c) {
                if (!std::isfinite(from[row][c]) || !std::isfinite(to[row][c])) {
                    return reject();
                }
            }
            rows[word] |= bit;
        } else {
            otherRowsChanged = true;
        }
    }
    transJumpSq += wzyxMaxStepXSq + wzyxMaxStepYSq;
    if (transJumpSq > maxFlatStep * maxFlatStep) {
        return reject();
    }
    if (otherRowsChanged && equalCardinality && transJumpSq > strictBaseStep * strictBaseStep) {
        return reject();
    }
    if (isPictureFont20 && otherRowsChanged &&
        (transJumpSq > 4.0F * 4.0F || pictureFontBasisChanged)) {
        return reject();
    }
    // Non-unique PictureFont20 quads (e.g. Star Medal slots + their drop shadows
    // + newly spawned golden glow/halo on medal pickup) can shift draw ordinals
    // by 1 when a sibling appears/disappears (unequal cardinality) or swaps UVs
    // (otherRowsChanged). Keep that strict guard for cardinality/UV shifts while
    // allowing equal-cardinality identical-UV UI groups (e.g. StageStartInfo
    // Mario x N and 3 Star Medals) to slide & fade smoothly at 60 FPS.
    if (isPictureFont20 && !strictUnique && (!equalCardinality || otherRowsChanged) &&
        transJumpSq > 0.25F) {
        const auto& prevFrag = previous.FragmentShader.Uniforms;
        const auto& currFrag = current.FragmentShader.Uniforms;
        if (prevFrag.CombinerBufferColor != currFrag.CombinerBufferColor ||
            prevFrag.TevConstants != currFrag.TevConstants) {
            return reject();
        }
        if (transJumpSq > 4.0F * 4.0F) {
            return reject();
        }
    }
    if (isHudFontSheet && otherRowsChanged && transJumpSq > 6.0F * 6.0F) {
        return reject();
    }
    return rows[0] != 0U || rows[1] != 0U;
}

// config/interp_rigid (desktop SM3DL_INTERP_RIGID; on by default since
// 2026-12-06, the owner: "something like this should be built in", a file or
// value starting with 0 turns it off): interpolate 3-row transform matrix
// groups (skinned bone palettes read through MOVA, and single model
// matrices) with per-axis linear scale, shortest-arc quaternion slerp, and
// linear translation so a large turn between two steps does not shrink or
// distort meshes (B37: Mario's face at the turns on the map).
std::atomic<int> gRigidMatrixBlendOverride{-1};
std::atomic<int> gCarryCameraRowsOverride{-1};
std::atomic<int> gCarryRowsProjectionOverride{-1};
std::atomic<int> gCarryParticlesOverride{-1};

bool RigidMatrixBlendConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_rigid").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_RIGID");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}

bool RigidMatrixBlendEnabled() {
    const int overrideMode = gRigidMatrixBlendOverride.load(std::memory_order_relaxed);
    if (overrideMode >= 0) return overrideMode != 0;
    return RigidMatrixBlendConfigured() !=
           Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kRigid);
}

} // namespace

bool Sm3dlPicaVisualLeadEnabled() {
    return LeadEnabled();
}

int Sm3dlPicaVisualLeadMode() {
    return LeadMode();
}

int Sm3dlPicaVisualConfiguredWeakPairPolicy() {
    return ConfiguredWeakPairPolicyValue();
}

void SetSm3dlPicaVisualWeakPairPolicy(int policy) noexcept {
    gWeakPairPolicyOverride.store(policy >= 0 && policy <= 2 ? policy : -1, std::memory_order_relaxed);
}

bool Sm3dlPicaVisualRigidMatrixBlendEnabled() {
    return RigidMatrixBlendEnabled();
}

void SetSm3dlPicaVisualRigidMatrixBlendOverride(int mode) noexcept {
    gRigidMatrixBlendOverride.store(mode == 0 || mode == 1 ? mode : -1, std::memory_order_relaxed);
}

void SetSm3dlPicaVisualCarryRowsProjectionOverride(int mode) noexcept {
    gCarryRowsProjectionOverride.store(mode == 0 || mode == 1 ? mode : -1, std::memory_order_relaxed);
}

void SetSm3dlPicaVisualCarryCameraRowsOverride(int mode) noexcept {
    gCarryCameraRowsOverride.store(mode == 0 || mode == 1 ? mode : -1, std::memory_order_relaxed);
}

void SetSm3dlPicaVisualCarryParticlesOverride(int mode) noexcept {
    gCarryParticlesOverride.store(mode == 0 || mode == 1 ? mode : -1, std::memory_order_relaxed);
}

void SetSm3dlPicaVisualNw4cViewMatrixUniforms(bool enabled) noexcept {
    gNw4cViewMatrixUniforms.store(enabled, std::memory_order_relaxed);
}

namespace {

size_t VertexFormatByteSize(Sm3dlPicaVertexFormat format) {
    switch (format) {
    case Sm3dlPicaVertexFormat::SignedByte:
    case Sm3dlPicaVertexFormat::UnsignedByte:
        return 1U;
    case Sm3dlPicaVertexFormat::SignedShort:
        return 2U;
    case Sm3dlPicaVertexFormat::Float:
        return 4U;
    }
    return 0U;
}

const Sm3dlPicaVulkanVertexBinding* FindVertexBinding(
    const Sm3dlPicaVulkanDrawPlan& plan, uint8_t binding) {
    const auto found = std::find_if(
        plan.VertexBindings.begin(), plan.VertexBindings.end(),
        [binding](const auto& candidate) {
            return candidate.Binding == binding;
        });
    return found != plan.VertexBindings.end() ? &*found : nullptr;
}

Sm3dlPicaVulkanVertexBinding* FindVertexBinding(std::span<Sm3dlPicaVulkanVertexBinding> bindings, uint8_t binding) {
    const auto found = std::find_if(bindings.begin(), bindings.end(),
        [binding](const auto& candidate) {
            return candidate.Binding == binding;
        });
    return found != bindings.end() ? &*found : nullptr;
}

bool EqualBytes(std::span<const uint8_t> left, std::span<const uint8_t> right) {
  return left.size() == right.size() &&
         (left.empty() || std::memcmp(left.data(), right.data(), left.size()) == 0);
}

bool EqualBindingBytes(const Sm3dlPicaVulkanVertexBinding &left,
                       const Sm3dlPicaVulkanVertexBinding &right) {
  if (left.SharedBytes != nullptr && left.SharedBytes == right.SharedBytes) {
    return left.SharedByteOffset == right.SharedByteOffset &&
           left.SharedByteSize == right.SharedByteSize;
  }
  if (left.ContentVersionAvailable && right.ContentVersionAvailable &&
      left.SourcePhysicalAddress == right.SourcePhysicalAddress &&
      left.ContentVersion == right.ContentVersion &&
      left.ResolvedBytes().size() == right.ResolvedBytes().size()) {
    return true;
  }
  return EqualBytes(left.ResolvedBytes(), right.ResolvedBytes());
}

bool EqualIndexBytes(const Sm3dlPicaVulkanDrawPlan &left,
                     const Sm3dlPicaVulkanDrawPlan &right) {
  if (left.SharedIndexBytes != nullptr &&
      left.SharedIndexBytes == right.SharedIndexBytes) {
    return true;
  }
  if (left.IndexContentVersionAvailable && right.IndexContentVersionAvailable &&
      left.IndexPhysicalAddress == right.IndexPhysicalAddress &&
      left.IndexContentVersion == right.IndexContentVersion) {
    return true;
  }
  return EqualBytes(left.ResolvedIndexBytes(), right.ResolvedIndexBytes());
}

const Sm3dlPicaVulkanVertexBinding* FindVertexBindingHint(
    const Sm3dlPicaVulkanDrawPlan& plan, uint8_t binding, size_t hint) noexcept {
    if (hint < plan.VertexBindings.size() &&
        plan.VertexBindings[hint].Binding == binding) {
        return &plan.VertexBindings[hint];
    }
    return FindVertexBinding(plan, binding);
}

// Unique 2D wipe/iris draws (e.g. the 24-vertex WipeRing circle) animate by
// rewriting only vertex positions (Location 0) while keeping all UV, colour,
// and index bytes identical. Allow 60fps per-vertex blending only when every
// non-position attribute is byte-identical so font/atlas UV swaps never blend.
bool FlatPerVertexPositionOnly(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current) {
    if (!FlatBlendEnabled() || IsPictureFont20Texture(current) ||
        previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.VertexCount != current.VertexCount || previous.BaseVertex != current.BaseVertex ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        previous.VertexAttributes.size() != current.VertexAttributes.size() ||
        !CompatibleFlatWidePlacement(previous.State.Viewport, current.State.Viewport) ||
        !EqualIndexBytes(previous, current)) {
        return false;
    }
    bool anyBindingDiff = false;
    for (size_t idx = 0; idx < current.VertexBindings.size(); ++idx) {
        const auto& right = current.VertexBindings[idx];
        const auto* left = FindVertexBindingHint(previous, right.Binding, idx);
        if (left == nullptr || left->InputRate != right.InputRate || left->ByteStride != right.ByteStride) {
            return false;
        }
        const auto leftBytes = left->ResolvedBytes();
        const auto rightBytes = right.ResolvedBytes();
        if (leftBytes.size() != rightBytes.size()) return false;
        const bool same = leftBytes.empty() || std::memcmp(leftBytes.data(), rightBytes.data(), leftBytes.size()) == 0;
        if (!same) {
            if (right.InputRate != Sm3dlPicaVertexInputRate::PerVertex) return false;
            anyBindingDiff = true;
        }
    }
    if (!anyBindingDiff) return false;
    bool anyPosDiff = false;
    for (const auto& attr : current.VertexAttributes) {
        const auto* left = FindVertexBinding(previous, attr.Binding);
        const auto* right = FindVertexBinding(current, attr.Binding);
        if (left == nullptr || right == nullptr || left->InputRate != Sm3dlPicaVertexInputRate::PerVertex) {
            continue;
        }
        const size_t componentBytes = VertexFormatByteSize(attr.Format);
        const size_t attrBytes = componentBytes * attr.ComponentCount;
        const auto leftBytes = left->ResolvedBytes();
        const auto rightBytes = right->ResolvedBytes();
        if (left->ByteStride == 0U || attr.ByteOffset > left->ByteStride ||
            attrBytes > left->ByteStride - attr.ByteOffset) {
            return false;
        }
        bool attrDiff = false;
        for (size_t off = attr.ByteOffset; off + attrBytes <= leftBytes.size(); off += left->ByteStride) {
            if (std::memcmp(leftBytes.data() + off, rightBytes.data() + off, attrBytes) != 0) {
                attrDiff = true;
                break;
            }
        }
        if (attr.Location == 0U) {
            if (attrDiff) {
                if (attr.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
                    (current.VertexShader.TemporalProgram &&
                     !Fast::Renderer3ds::IsPicaVertexInputContinuousForPresentation(
                         current.VertexShader.TemporalProgram->Hooks, attr.Location))) {
                    return false;
                }
                if (attr.ComponentCount >= 2U &&
                    (attr.Format == Sm3dlPicaVertexFormat::Float ||
                     attr.Format == Sm3dlPicaVertexFormat::SignedShort)) {
                    float prevMinX = std::numeric_limits<float>::infinity();
                    float prevMaxX = -std::numeric_limits<float>::infinity();
                    float curMinX = std::numeric_limits<float>::infinity();
                    float curMaxX = -std::numeric_limits<float>::infinity();
                    float midMinX = std::numeric_limits<float>::infinity();
                    float midMaxX = -std::numeric_limits<float>::infinity();
                    float prevMinY = std::numeric_limits<float>::infinity();
                    float prevMaxY = -std::numeric_limits<float>::infinity();
                    float curMinY = std::numeric_limits<float>::infinity();
                    float curMaxY = -std::numeric_limits<float>::infinity();
                    float midMinY = std::numeric_limits<float>::infinity();
                    float midMaxY = -std::numeric_limits<float>::infinity();
                    for (size_t off = attr.ByteOffset; off + attrBytes <= leftBytes.size(); off += left->ByteStride) {
                        float lx = 0.0F, ly = 0.0F, rx = 0.0F, ry = 0.0F;
                        if (attr.Format == Sm3dlPicaVertexFormat::Float) {
                            float lxy[2], rxy[2];
                            std::memcpy(lxy, leftBytes.data() + off, sizeof(lxy));
                            std::memcpy(rxy, rightBytes.data() + off, sizeof(rxy));
                            lx = lxy[0]; ly = lxy[1];
                            rx = rxy[0]; ry = rxy[1];
                        } else {
                            int16_t lxy[2], rxy[2];
                            std::memcpy(lxy, leftBytes.data() + off, sizeof(lxy));
                            std::memcpy(rxy, rightBytes.data() + off, sizeof(rxy));
                            lx = static_cast<float>(lxy[0]); ly = static_cast<float>(lxy[1]);
                            rx = static_cast<float>(rxy[0]); ry = static_cast<float>(rxy[1]);
                        }
                        if (!std::isfinite(lx) || !std::isfinite(ly) ||
                            !std::isfinite(rx) || !std::isfinite(ry)) {
                            return false;
                        }
                        const float mx = 0.5F * (lx + rx);
                        const float my = 0.5F * (ly + ry);
                        prevMinX = std::min(prevMinX, lx); prevMaxX = std::max(prevMaxX, lx);
                        curMinX = std::min(curMinX, rx); curMaxX = std::max(curMaxX, rx);
                        midMinX = std::min(midMinX, mx); midMaxX = std::max(midMaxX, mx);
                        prevMinY = std::min(prevMinY, ly); prevMaxY = std::max(prevMaxY, ly);
                        curMinY = std::min(curMinY, ry); curMaxY = std::max(curMaxY, ry);
                        midMinY = std::min(midMinY, my); midMaxY = std::max(midMaxY, my);
                    }
                    const float minSpanX = std::min(prevMaxX - prevMinX, curMaxX - curMinX);
                    const float minSpanY = std::min(prevMaxY - prevMinY, curMaxY - curMinY);
                    if ((minSpanX > 1.0e-3F && (midMaxX - midMinX) < 0.1F * minSpanX) ||
                        (minSpanY > 1.0e-3F && (midMaxY - midMinY) < 0.1F * minSpanY)) {
                        return false;
                    }
                }
                anyPosDiff = true;
            }
        } else if (attrDiff) {
            return false;
        }
    }
    return anyPosDiff;
}

inline long RoundHalfAwayFromZeroFinite(float value) noexcept {
    if (std::isfinite(value) && std::abs(value) <= 65536.0F) [[likely]] {
        // Every float in [-65536, 65536] converts exactly to double and has at
        // most 40 bits of precision needed when adding/subtracting 0.5 (double
        // has 53 mantissa bits), so truncation matches std::lround bit-for-bit.
        const double d = static_cast<double>(value);
        return static_cast<long>(d >= 0.0 ? (d + 0.5) : (d - 0.5));
    }
    return std::lround(value);
}

bool InterpolatableVertexValuesDiffer(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    Sm3dlPicaVertexInputRate inputRate) {
    bool candidateBytesDiffer = false;
    for (size_t idx = 0; idx < current.VertexBindings.size(); ++idx) {
        const auto& right = current.VertexBindings[idx];
        if (right.InputRate != inputRate) {
            continue;
        }
        const auto* left = FindVertexBindingHint(previous, right.Binding, idx);
        if (left != nullptr && left->InputRate == inputRate &&
            left->ByteStride == right.ByteStride &&
            !EqualBindingBytes(*left, right)) {
          candidateBytesDiffer = true;
          break;
        }
    }
    if (!candidateBytesDiffer) {
        return false;
    }
    for (const auto& attribute : current.VertexAttributes) {
        if (attribute.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
            (current.VertexShader.TemporalProgram &&
             !Fast::Renderer3ds::IsPicaVertexInputContinuousForPresentation(
                 current.VertexShader.TemporalProgram->Hooks, attribute.Location))) {
            continue;
        }
        const auto* left = FindVertexBinding(previous, attribute.Binding);
        const auto* right = FindVertexBinding(current, attribute.Binding);
        const size_t componentBytes = VertexFormatByteSize(attribute.Format);
        const size_t attributeBytes =
            componentBytes * attribute.ComponentCount;
        const auto leftBytes = left != nullptr ? left->ResolvedBytes()
                                               : std::span<const uint8_t>{};
        const auto rightBytes = right != nullptr ? right->ResolvedBytes()
                                                 : std::span<const uint8_t>{};
        if (left == nullptr || right == nullptr ||
            left->InputRate != inputRate || right->InputRate != inputRate ||
            left->ByteStride == 0U || left->ByteStride != right->ByteStride ||
            leftBytes.size() != rightBytes.size() ||
            attribute.ByteOffset > left->ByteStride ||
            attributeBytes > left->ByteStride - attribute.ByteOffset) {
          continue;
        }
        for (size_t offset = attribute.ByteOffset;
             offset + attributeBytes <= leftBytes.size();
             offset += left->ByteStride) {
          if (!std::equal(leftBytes.begin() + offset,
                          leftBytes.begin() + offset + attributeBytes,
                          rightBytes.begin() + offset)) {
            return true;
          }
        }
    }
    return false;
}

bool InterpolateVertexValues(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaVertexInputRate inputRate,
    std::span<Sm3dlPicaVulkanVertexBinding> outputBindings) {
    bool interpolated = false;
    for (const auto& attribute : current.VertexAttributes) {
        if (attribute.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
            (current.VertexShader.TemporalProgram &&
             !Fast::Renderer3ds::IsPicaVertexInputContinuousForPresentation(
                 current.VertexShader.TemporalProgram->Hooks, attribute.Location))) {
            continue;
        }
        const auto* left = FindVertexBinding(previous, attribute.Binding);
        const auto* right = FindVertexBinding(current, attribute.Binding);
        auto* destination = FindVertexBinding(outputBindings, attribute.Binding);
        const size_t componentBytes = VertexFormatByteSize(attribute.Format);
        const size_t componentCount = attribute.ComponentCount;
        const size_t attributeBytes = componentBytes * componentCount;
        const auto leftBytes = left != nullptr ? left->ResolvedBytes()
                                               : std::span<const uint8_t>{};
        const auto rightBytes = right != nullptr ? right->ResolvedBytes()
                                                 : std::span<const uint8_t>{};
        if (left == nullptr || right == nullptr || destination == nullptr ||
            left->InputRate != inputRate || right->InputRate != inputRate ||
            destination->InputRate != inputRate || left->ByteStride == 0U ||
            left->ByteStride != right->ByteStride ||
            left->ByteStride != destination->ByteStride ||
            leftBytes.size() != rightBytes.size() ||
            leftBytes.size() != destination->ResolvedBytes().size() ||
            attribute.ByteOffset > left->ByteStride ||
            attributeBytes > left->ByteStride - attribute.ByteOffset) {
            continue;
        }
        const size_t stride = left->ByteStride;
        const size_t totalBytes = leftBytes.size();
        const uint8_t* const leftData = leftBytes.data();
        const uint8_t* const rightData = rightBytes.data();
        auto& destinationBytes = destination->MutableBytes();
        uint8_t* const dstData = destinationBytes.data();

        switch (attribute.Format) {
        case Sm3dlPicaVertexFormat::Float: {
            if (attribute.ByteOffset == 0U && attributeBytes == stride &&
                dstData != leftData && dstData != rightData) {
                const size_t floatCount = (totalBytes / stride) * componentCount;
                size_t i = 0;
                bool anyDiff = false;
                bool hasNonFinite = false;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vAlpha = vdupq_n_f32(alpha);
                const uint32x4_t expMask = vdupq_n_u32(0x7F800000U);
                const uint32x4_t expAdd = vdupq_n_u32(0x00800000U);
                uint32x4_t nonFiniteVec = vdupq_n_u32(0U);
                uint32x4_t allEqVec = vdupq_n_u32(~uint32_t{0});
                for (; i + 8U <= floatCount; i += 8U) {
                    const float32x4_t vl0 = vld1q_f32(reinterpret_cast<const float*>(leftData + i * 4U));
                    const float32x4_t vr0 = vld1q_f32(reinterpret_cast<const float*>(rightData + i * 4U));
                    const float32x4_t vl1 = vld1q_f32(reinterpret_cast<const float*>(leftData + (i + 4U) * 4U));
                    const float32x4_t vr1 = vld1q_f32(reinterpret_cast<const float*>(rightData + (i + 4U) * 4U));
                    const float32x4_t vd0 = vl0 + (vr0 - vl0) * vAlpha;
                    const float32x4_t vd1 = vl1 + (vr1 - vl1) * vAlpha;
                    vst1q_f32(reinterpret_cast<float*>(dstData + i * 4U), vd0);
                    vst1q_f32(reinterpret_cast<float*>(dstData + (i + 4U) * 4U), vd1);
                    allEqVec = vandq_u32(allEqVec, vandq_u32(vceqq_f32(vl0, vr0), vceqq_f32(vl1, vr1)));
                    const uint32x4_t nf0 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vd0), expMask), expAdd);
                    const uint32x4_t nf1 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vd1), expMask), expAdd);
                    nonFiniteVec = vorrq_u32(nonFiniteVec, vorrq_u32(nf0, nf1));
                }
                for (; i + 4U <= floatCount; i += 4U) {
                    const float32x4_t vl0 = vld1q_f32(reinterpret_cast<const float*>(leftData + i * 4U));
                    const float32x4_t vr0 = vld1q_f32(reinterpret_cast<const float*>(rightData + i * 4U));
                    const float32x4_t vd0 = vl0 + (vr0 - vl0) * vAlpha;
                    vst1q_f32(reinterpret_cast<float*>(dstData + i * 4U), vd0);
                    allEqVec = vandq_u32(allEqVec, vceqq_f32(vl0, vr0));
                    nonFiniteVec = vorrq_u32(
                        nonFiniteVec,
                        vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vd0), expMask), expAdd));
                }
                anyDiff = vminvq_u32(allEqVec) == 0U;
                hasNonFinite = vmaxvq_u32(vshrq_n_u32(nonFiniteVec, 31)) != 0U;
#elif defined(__SSE2__) && !defined(__FMA__)
                const __m128 vAlpha = _mm_set1_ps(alpha);
                const __m128i expMask = _mm_set1_epi32(0x7F800000);
                const __m128i expAdd = _mm_set1_epi32(0x00800000);
                __m128i nonFiniteVec = _mm_setzero_si128();
                __m128 allEqVec = _mm_cmpeq_ps(_mm_setzero_ps(), _mm_setzero_ps());
                for (; i + 8U <= floatCount; i += 8U) {
                    const __m128 vl0 = _mm_loadu_ps(reinterpret_cast<const float*>(leftData + i * 4U));
                    const __m128 vr0 = _mm_loadu_ps(reinterpret_cast<const float*>(rightData + i * 4U));
                    const __m128 vl1 = _mm_loadu_ps(reinterpret_cast<const float*>(leftData + (i + 4U) * 4U));
                    const __m128 vr1 = _mm_loadu_ps(reinterpret_cast<const float*>(rightData + (i + 4U) * 4U));
                    const __m128 vd0 = _mm_add_ps(vl0, _mm_mul_ps(_mm_sub_ps(vr0, vl0), vAlpha));
                    const __m128 vd1 = _mm_add_ps(vl1, _mm_mul_ps(_mm_sub_ps(vr1, vl1), vAlpha));
                    _mm_storeu_ps(reinterpret_cast<float*>(dstData + i * 4U), vd0);
                    _mm_storeu_ps(reinterpret_cast<float*>(dstData + (i + 4U) * 4U), vd1);
                    allEqVec = _mm_and_ps(allEqVec, _mm_and_ps(_mm_cmpeq_ps(vl0, vr0), _mm_cmpeq_ps(vl1, vr1)));
                    const __m128i nf0 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vd0), expMask), expAdd);
                    const __m128i nf1 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vd1), expMask), expAdd);
                    nonFiniteVec = _mm_or_si128(nonFiniteVec, _mm_or_si128(nf0, nf1));
                }
                for (; i + 4U <= floatCount; i += 4U) {
                    const __m128 vl0 = _mm_loadu_ps(reinterpret_cast<const float*>(leftData + i * 4U));
                    const __m128 vr0 = _mm_loadu_ps(reinterpret_cast<const float*>(rightData + i * 4U));
                    const __m128 vd0 = _mm_add_ps(vl0, _mm_mul_ps(_mm_sub_ps(vr0, vl0), vAlpha));
                    _mm_storeu_ps(reinterpret_cast<float*>(dstData + i * 4U), vd0);
                    allEqVec = _mm_and_ps(allEqVec, _mm_cmpeq_ps(vl0, vr0));
                    nonFiniteVec = _mm_or_si128(
                        nonFiniteVec,
                        _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vd0), expMask), expAdd));
                }
                anyDiff = _mm_movemask_ps(allEqVec) != 0xF;
                hasNonFinite = _mm_movemask_ps(_mm_castsi128_ps(nonFiniteVec)) != 0;
#else
                uint32_t anyNonFinite = 0U;
                for (; i + 4U <= floatCount; i += 4U) {
                    float lf[4], rf[4], df[4];
                    uint32_t lu[4], ru[4];
                    std::memcpy(lf, leftData + i * 4U, 16U);
                    std::memcpy(rf, rightData + i * 4U, 16U);
                    std::memcpy(lu, lf, 16U);
                    std::memcpy(ru, rf, 16U);
                    for (size_t k = 0; k < 4U; ++k) {
                        anyNonFinite |= ((lu[k] & 0x7F800000U) + 0x00800000U) |
                                        ((ru[k] & 0x7F800000U) + 0x00800000U);
                        anyDiff |= (lf[k] != rf[k]);
                        df[k] = lf[k] + (rf[k] - lf[k]) * alpha;
                    }
                    std::memcpy(dstData + i * 4U, df, 16U);
                }
                hasNonFinite = (anyNonFinite & 0x80000000U) != 0U;
#endif
                for (; i < floatCount; ++i) {
                    float lv = 0.0F, rv = 0.0F;
                    std::memcpy(&lv, leftData + i * 4U, 4U);
                    std::memcpy(&rv, rightData + i * 4U, 4U);
                    const float encoded = InterpolateFinite(lv, rv, alpha);
                    std::memcpy(dstData + i * 4U, &encoded, 4U);
                    anyDiff |= (lv != rv);
                }
                if (hasNonFinite) [[unlikely]] {
                    for (size_t k = 0; k < (floatCount & ~size_t{3U}); ++k) {
                        float lv = 0.0F, rv = 0.0F;
                        std::memcpy(&lv, leftData + k * 4U, 4U);
                        std::memcpy(&rv, rightData + k * 4U, 4U);
                        const float encoded = InterpolateFinite(lv, rv, alpha);
                        std::memcpy(dstData + k * 4U, &encoded, 4U);
                    }
                }
                interpolated |= anyDiff;
            } else {
                for (size_t recordOffset = attribute.ByteOffset;
                     recordOffset + attributeBytes <= totalBytes;
                     recordOffset += stride) {
                    for (size_t component = 0; component < componentCount; ++component) {
                        const size_t offset = recordOffset + component * 4U;
                        float leftValue = 0.0F;
                        float rightValue = 0.0F;
                        std::memcpy(&leftValue, leftData + offset, 4U);
                        std::memcpy(&rightValue, rightData + offset, 4U);
                        const float encoded = InterpolateFinite(leftValue, rightValue, alpha);
                        std::memcpy(dstData + offset, &encoded, 4U);
                        interpolated |= leftValue != rightValue;
                    }
                }
            }
            break;
        }
        case Sm3dlPicaVertexFormat::SignedShort: {
            for (size_t recordOffset = attribute.ByteOffset;
                 recordOffset + attributeBytes <= totalBytes;
                 recordOffset += stride) {
                for (size_t component = 0; component < componentCount; ++component) {
                    const size_t offset = recordOffset + component * 2U;
                    int16_t leftValue = 0;
                    int16_t rightValue = 0;
                    std::memcpy(&leftValue, leftData + offset, 2U);
                    std::memcpy(&rightValue, rightData + offset, 2U);
                    if (leftValue == rightValue) {
                        std::memcpy(dstData + offset, &leftValue, 2U);
                        continue;
                    }
                    const auto value = std::clamp<long>(
                        RoundHalfAwayFromZeroFinite(InterpolateFinite(static_cast<float>(leftValue),
                                                                      static_cast<float>(rightValue), alpha)),
                        std::numeric_limits<int16_t>::min(),
                        std::numeric_limits<int16_t>::max());
                    const int16_t encoded = static_cast<int16_t>(value);
                    std::memcpy(dstData + offset, &encoded, 2U);
                    interpolated = true;
                }
            }
            break;
        }
        case Sm3dlPicaVertexFormat::SignedByte: {
            for (size_t recordOffset = attribute.ByteOffset;
                 recordOffset + attributeBytes <= totalBytes;
                 recordOffset += stride) {
                for (size_t component = 0; component < componentCount; ++component) {
                    const size_t offset = recordOffset + component;
                    const int8_t leftValue = static_cast<int8_t>(leftData[offset]);
                    const int8_t rightValue = static_cast<int8_t>(rightData[offset]);
                    if (leftValue == rightValue) {
                        dstData[offset] = static_cast<uint8_t>(leftValue);
                        continue;
                    }
                    const auto value = std::clamp<long>(
                        RoundHalfAwayFromZeroFinite(InterpolateFinite(static_cast<float>(leftValue),
                                                                      static_cast<float>(rightValue), alpha)),
                        std::numeric_limits<int8_t>::min(),
                        std::numeric_limits<int8_t>::max());
                    dstData[offset] = static_cast<uint8_t>(static_cast<int8_t>(value));
                    interpolated = true;
                }
            }
            break;
        }
        case Sm3dlPicaVertexFormat::UnsignedByte:
            break;
        }
    }
    return interpolated;
}

inline constexpr uint64_t kFloatExpMask64 = 0x7F8000007F800000ULL;
inline constexpr uint64_t kFloatExpAdd64 = 0x0080000000800000ULL;
inline constexpr uint64_t kFloatSignBit64 = 0x8000000080000000ULL;

// Exact IEEE-754 element-wise float inequality (`a[i] != b[i]`) over contiguous
// float buffers in a single SIMD pass (handles -0.0f == +0.0f, +inf == +inf,
// and NaN != NaN identically to scalar operator!=).
inline bool FloatArraysDiffer(const float* a, const float* b, size_t count) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 16U <= count; i += 16U) {
        const uint32x4_t e0 = vceqq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const uint32x4_t e1 = vceqq_f32(vld1q_f32(a + i + 4U), vld1q_f32(b + i + 4U));
        const uint32x4_t e2 = vceqq_f32(vld1q_f32(a + i + 8U), vld1q_f32(b + i + 8U));
        const uint32x4_t e3 = vceqq_f32(vld1q_f32(a + i + 12U), vld1q_f32(b + i + 12U));
        const uint32x4_t all = vandq_u32(vandq_u32(e0, e1), vandq_u32(e2, e3));
        if (vminvq_u32(all) == 0U) return true;
    }
    for (; i + 4U <= count; i += 4U) {
        if (vminvq_u32(vceqq_f32(vld1q_f32(a + i), vld1q_f32(b + i))) == 0U) return true;
    }
#elif defined(__SSE2__)
    for (; i + 16U <= count; i += 16U) {
        const __m128 e0 = _mm_cmpeq_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        const __m128 e1 = _mm_cmpeq_ps(_mm_loadu_ps(a + i + 4U), _mm_loadu_ps(b + i + 4U));
        const __m128 e2 = _mm_cmpeq_ps(_mm_loadu_ps(a + i + 8U), _mm_loadu_ps(b + i + 8U));
        const __m128 e3 = _mm_cmpeq_ps(_mm_loadu_ps(a + i + 12U), _mm_loadu_ps(b + i + 12U));
        const __m128 all = _mm_and_ps(_mm_and_ps(e0, e1), _mm_and_ps(e2, e3));
        if (_mm_movemask_ps(all) != 0xF) return true;
    }
    for (; i + 4U <= count; i += 4U) {
        if (_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i))) != 0xF) {
            return true;
        }
    }
#endif
    for (; i < count; ++i) {
        if (a[i] != b[i]) return true;
    }
    return false;
}

// True when `left` and `right` have identical IEEE-754 bit patterns and
// (for non-endpoint alpha) contain no -0.0f (0x80000000), checked in one SIMD pass.
// Under that condition InterpolateFinite(x, x, alpha) preserves every bit.
template <typename T>
bool SameInterpolatedFloatBlock(const T& left, const T& right, bool endpoint) noexcept {
    static_assert(sizeof(T) % sizeof(uint32_t) == 0U);
    if (endpoint) {
        return &left == &right || std::memcmp(&left, &right, sizeof(T)) == 0;
    }
    constexpr size_t count = sizeof(T) / sizeof(uint32_t);
    const auto* a = reinterpret_cast<const uint8_t*>(&left);
    const auto* b = reinterpret_cast<const uint8_t*>(&right);
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t negZero = vdupq_n_u32(0x80000000U);
    for (; i + 16U <= count; i += 16U) {
        const uint32x4_t a0 = vld1q_u32(reinterpret_cast<const uint32_t*>(a + i * 4U));
        const uint32x4_t b0 = vld1q_u32(reinterpret_cast<const uint32_t*>(b + i * 4U));
        const uint32x4_t a1 = vld1q_u32(reinterpret_cast<const uint32_t*>(a + (i + 4U) * 4U));
        const uint32x4_t b1 = vld1q_u32(reinterpret_cast<const uint32_t*>(b + (i + 4U) * 4U));
        const uint32x4_t a2 = vld1q_u32(reinterpret_cast<const uint32_t*>(a + (i + 8U) * 4U));
        const uint32x4_t b2 = vld1q_u32(reinterpret_cast<const uint32_t*>(b + (i + 8U) * 4U));
        const uint32x4_t a3 = vld1q_u32(reinterpret_cast<const uint32_t*>(a + (i + 12U) * 4U));
        const uint32x4_t b3 = vld1q_u32(reinterpret_cast<const uint32_t*>(b + (i + 12U) * 4U));
        const uint32x4_t bad0 = vorrq_u32(veorq_u32(a0, b0), vceqq_u32(a0, negZero));
        const uint32x4_t bad1 = vorrq_u32(veorq_u32(a1, b1), vceqq_u32(a1, negZero));
        const uint32x4_t bad2 = vorrq_u32(veorq_u32(a2, b2), vceqq_u32(a2, negZero));
        const uint32x4_t bad3 = vorrq_u32(veorq_u32(a3, b3), vceqq_u32(a3, negZero));
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(bad0, bad1), vorrq_u32(bad2, bad3))) != 0U) {
            return false;
        }
    }
    for (; i + 4U <= count; i += 4U) {
        const uint32x4_t a0 = vld1q_u32(reinterpret_cast<const uint32_t*>(a + i * 4U));
        const uint32x4_t b0 = vld1q_u32(reinterpret_cast<const uint32_t*>(b + i * 4U));
        if (vmaxvq_u32(vorrq_u32(veorq_u32(a0, b0), vceqq_u32(a0, negZero))) != 0U) {
            return false;
        }
    }
#elif defined(__SSE2__)
    const __m128i negZero = _mm_set1_epi32(static_cast<int>(0x80000000U));
    const __m128i zero = _mm_setzero_si128();
    for (; i + 16U <= count; i += 16U) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4U));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4U));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + (i + 4U) * 4U));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + (i + 4U) * 4U));
        const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + (i + 8U) * 4U));
        const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + (i + 8U) * 4U));
        const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + (i + 12U) * 4U));
        const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + (i + 12U) * 4U));
        const __m128i bad0 = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_cmpeq_epi32(a0, negZero));
        const __m128i bad1 = _mm_or_si128(_mm_xor_si128(a1, b1), _mm_cmpeq_epi32(a1, negZero));
        const __m128i bad2 = _mm_or_si128(_mm_xor_si128(a2, b2), _mm_cmpeq_epi32(a2, negZero));
        const __m128i bad3 = _mm_or_si128(_mm_xor_si128(a3, b3), _mm_cmpeq_epi32(a3, negZero));
        const __m128i bad = _mm_or_si128(_mm_or_si128(bad0, bad1), _mm_or_si128(bad2, bad3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(bad, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 4U <= count; i += 4U) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4U));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4U));
        const __m128i bad = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_cmpeq_epi32(a0, negZero));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(bad, zero)) != 0xFFFF) {
            return false;
        }
    }
#endif
    for (; i < count; ++i) {
        uint32_t wa = 0U, wb = 0U;
        std::memcpy(&wa, a + i * 4U, 4U);
        std::memcpy(&wb, b + i * 4U, 4U);
        if (wa != wb || wa == 0x80000000U) {
            return false;
        }
    }
    return true;
}

inline uint32_t DiffFloatRows4Mask(const std::array<float, 4>* a,
                                   const std::array<float, 4>* b) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t d0 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a[0].data())),
                                    vreinterpretq_u32_f32(vld1q_f32(b[0].data())));
    const uint32x4_t d1 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a[1].data())),
                                    vreinterpretq_u32_f32(vld1q_f32(b[1].data())));
    const uint32x4_t d2 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a[2].data())),
                                    vreinterpretq_u32_f32(vld1q_f32(b[2].data())));
    const uint32x4_t d3 = veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a[3].data())),
                                    vreinterpretq_u32_f32(vld1q_f32(b[3].data())));
    if (vmaxvq_u32(vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3))) == 0U) {
        return 0U;
    }
    uint32_t mask = 0U;
    if (vmaxvq_u32(d0) != 0U) mask |= 1U;
    if (vmaxvq_u32(d1) != 0U) mask |= 2U;
    if (vmaxvq_u32(d2) != 0U) mask |= 4U;
    if (vmaxvq_u32(d3) != 0U) mask |= 8U;
    return mask;
#elif defined(__SSE2__)
    const auto* ap = reinterpret_cast<const __m128i*>(a);
    const auto* bp = reinterpret_cast<const __m128i*>(b);
    const __m128i zero = _mm_setzero_si128();
    const __m128i d0 = _mm_xor_si128(_mm_loadu_si128(ap), _mm_loadu_si128(bp));
    const __m128i d1 = _mm_xor_si128(_mm_loadu_si128(ap + 1), _mm_loadu_si128(bp + 1));
    const __m128i d2 = _mm_xor_si128(_mm_loadu_si128(ap + 2), _mm_loadu_si128(bp + 2));
    const __m128i d3 = _mm_xor_si128(_mm_loadu_si128(ap + 3), _mm_loadu_si128(bp + 3));
    const __m128i d = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(d, zero)) == 0xFFFF) {
        return 0U;
    }
    uint32_t mask = 0U;
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(d0, zero)) != 0xFFFF) mask |= 1U;
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(d1, zero)) != 0xFFFF) mask |= 2U;
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(d2, zero)) != 0xFFFF) mask |= 4U;
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(d3, zero)) != 0xFFFF) mask |= 8U;
    return mask;
#else
    uint32_t mask = 0U;
    if (!SameFloatRowBits(a[0], b[0])) mask |= 1U;
    if (!SameFloatRowBits(a[1], b[1])) mask |= 2U;
    if (!SameFloatRowBits(a[2], b[2])) mask |= 4U;
    if (!SameFloatRowBits(a[3], b[3])) mask |= 8U;
    return mask;
#endif
}

inline bool SameFloatRows3Bits(const std::array<float, 4>* a,
                               const std::array<float, 4>* b) noexcept {
    return SameFloatRowBits(a[0], b[0]) && SameFloatRowBits(a[1], b[1]) &&
           SameFloatRowBits(a[2], b[2]);
}

inline uint32_t ActiveVertexFloatPageMask(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    if (previous.DeferredMetaValid.Value && current.DeferredMetaValid.Value) {
        return previous.VertexFloatUniformNonZeroPageMask |
               current.VertexFloatUniformNonZeroPageMask;
    }
    return 0x00FFFFFFU;
}

inline uint16_t ActiveLoaderMask(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    if (previous.DeferredMetaValid.Value && current.DeferredMetaValid.Value) {
        return static_cast<uint16_t>(previous.NonZeroLoaderMask |
                                     current.NonZeroLoaderMask);
    }
    return 0x0FFFU;
}

bool ContinuousVertexUniformValuesDiffer(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current) {
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(before)>> == 96U);
    const uint32_t activePages = ActiveVertexFloatPageMask(previous, current);
    // Rows [0, 0x59) are unconditionally continuous.
    if (activePages == 0x00FFFFFFU) {
        if (FloatArraysDiffer(before[0].data(), after[0].data(), 0x59U * 4U)) {
            return true;
        }
    } else {
        for (uint32_t pages = activePages & 0x003FFFFFU; pages != 0U;
             pages &= pages - 1U) {
            const size_t row = static_cast<size_t>(std::countr_zero(pages)) * 4U;
            if (FloatArraysDiffer(before[row].data(), after[row].data(), 16U)) {
                return true;
            }
        }
        if ((activePages & (uint32_t{1U} << 22U)) != 0U &&
            before[0x58U] != after[0x58U]) {
            return true;
        }
    }
    const bool nw4cView = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    const size_t limit = std::min(before.size(), nw4cView ? size_t{0x5DU} : size_t{0x5CU});
    for (size_t index = 0x59U; index < limit; ++index) {
        if (!IsContinuousVertexUniform(index, nw4cView) ||
            (activePages & (uint32_t{1U} << (index >> 2U))) == 0U) {
            continue;
        }
        if (before[index] != after[index]) {
            return true;
        }
    }
    return false;
}

// Bit 61 marks process-unique synthetic LightingRevisions minted for
// interpolated draws sharing a (prevRev, curRev) pair within a single sample:
// never 0, never kSm3dlPicaLightingDisabledRevision (bits 63|62), never sets
// CleanBit (bit 63), and disjoint from real decoded lighting revisions (bit 61 = 0).
inline constexpr uint64_t kSm3dlPicaSyntheticLightingRevisionBit = 1ULL << 61U;

inline bool IsMemoizableLightingRevision(uint64_t revision) noexcept {
    return revision != 0U && revision != kSm3dlPicaLightingDisabledRevision;
}

inline uint64_t NextSyntheticInterpolatedLightingRevision() noexcept {
    static std::atomic<uint64_t> counter{1U};
    const uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
    return kSm3dlPicaSyntheticLightingRevisionBit |
           (seq & (kSm3dlPicaSyntheticLightingRevisionBit - 1U));
}

struct VisualLightingDiffMemo {
    struct Entry {
        uint64_t PrevRev = 0U;
        uint64_t CurRev = 0U;
        bool Differ = false;
    };
    std::array<Entry, 8U> Entries{};
    uint8_t Count = 0U;
    uint8_t NextEvict = 0U;
};

struct VisualLightingSampleMemo {
    struct Entry {
        uint64_t PrevRev = 0U;
        uint64_t CurRev = 0U;
        uint64_t SyntheticRev = 0U;
        bool SameAsCurrent = false;
        Sm3dlPicaFragmentLightingUniformState Lighting{Sm3dlPicaUninitializedTag{}};
    };
    std::array<Entry, 8U> Entries{};
    uint8_t Count = 0U;
    uint8_t NextEvict = 0U;
};

bool ContinuousFragmentUniformValuesDiffer(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    VisualLightingDiffMemo* lightingMemo = nullptr) {
    const auto& prev = previous.FragmentShader.Uniforms;
    const auto& cur = current.FragmentShader.Uniforms;
    if (prev.ShadowBiasConstant != cur.ShadowBiasConstant ||
        prev.ShadowBiasLinear != cur.ShadowBiasLinear ||
        prev.CombinerBufferColor != cur.CombinerBufferColor ||
        prev.FogColor != cur.FogColor ||
        prev.TextureLodBias != cur.TextureLodBias) {
        return true;
    }
    if (FloatArraysDiffer(prev.TevConstants[0].data(), cur.TevConstants[0].data(),
                          prev.TevConstants.size() * 4U)) {
        return true;
    }
    static_assert(sizeof(Sm3dlPicaFragmentLightingUniformState) == 228U * sizeof(float));
    if (cur.LightingRevision != kSm3dlPicaLightingDisabledRevision &&
        prev.LightingRevision != kSm3dlPicaLightingDisabledRevision &&
        !((prev.LightingRevision & cur.LightingRevision &
           kSm3dlPicaLightingRevisionCleanBit) != 0U &&
          prev.LightingRevision == cur.LightingRevision)) {
        bool lightingDiffers = false;
        bool memoHit = false;
        const bool canMemo = lightingMemo != nullptr &&
                             IsMemoizableLightingRevision(prev.LightingRevision) &&
                             IsMemoizableLightingRevision(cur.LightingRevision);
        if (canMemo) {
            for (uint8_t i = 0U; i < lightingMemo->Count; ++i) {
                const auto& e = lightingMemo->Entries[i];
                if (e.PrevRev == prev.LightingRevision &&
                    e.CurRev == cur.LightingRevision) {
                    lightingDiffers = e.Differ;
                    memoHit = true;
                    break;
                }
            }
        }
        if (!memoHit) {
            lightingDiffers = FloatArraysDiffer(
                prev.Lighting.Specular0[0].data(),
                cur.Lighting.Specular0[0].data(), 228U);
            if (canMemo) {
                const uint8_t slot =
                    lightingMemo->Count < lightingMemo->Entries.size()
                        ? lightingMemo->Count++
                        : static_cast<uint8_t>(lightingMemo->NextEvict++ & 7U);
                lightingMemo->Entries[slot] = {
                    prev.LightingRevision, cur.LightingRevision, lightingDiffers};
            }
        }
        if (lightingDiffers) {
            return true;
        }
    }
    if (!(prev.FogLut.SameStorage(cur.FogLut) && prev.FogLut.IsCleanFinite()) &&
        FloatArraysDiffer(prev.FogLut.Values()[0].data(), cur.FogLut.Values()[0].data(),
                          prev.FogLut.Values().size() * 2U)) {
        return true;
    }
    return false;
}

// The placement of one draw moved a little between two steps: its corner or
// its canvas shift changed, within what CompatibleFlatWidePlacement takes for
// one element in motion. An in-between frame then places it part of the way,
// like its size; otherwise the corner and the shift are the current step's
// (two unrelated placements have no in-between). Atomic-repositioning groups
// such as bottom-aligned subtitle blocks (NoPlacementGlide) never glide, so
// matched earlier lines stay locked to newly wrapped lines on in-between frames.
bool ViewportPlacementGlides(const Sm3dlPicaViewportState& previous,
                             const Sm3dlPicaViewportState& current) noexcept {
    if (previous.NoPlacementGlide || current.NoPlacementGlide) {
        return false;
    }
    return (previous.CornerX != current.CornerX || previous.CornerY != current.CornerY ||
            previous.WideCanvasShift != current.WideCanvasShift) &&
           previous.WidePlacement == current.WidePlacement && previous.ZBuffering == current.ZBuffering &&
           CompatibleFlatWidePlacement(previous, current);
}

bool ContinuousViewportValuesDiffer(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current) {
    return previous.State.Viewport.HalfWidth !=
               current.State.Viewport.HalfWidth ||
           previous.State.Viewport.HalfHeight !=
               current.State.Viewport.HalfHeight ||
           previous.State.Viewport.DepthRange !=
               current.State.Viewport.DepthRange ||
           previous.State.Viewport.NearPlane !=
               current.State.Viewport.NearPlane ||
           ViewportPlacementGlides(previous.State.Viewport, current.State.Viewport);
}

inline void UpdateRowNormalizedDelta(const std::array<float, 4>& beforeRow,
                                     const std::array<float, 4>& afterRow,
                                     double& maximum) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t bf = vld1q_f32(beforeRow.data());
    const float32x4_t af = vld1q_f32(afterRow.data());
    const float64x2_t diffLo = vabsq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(af)), vcvt_f64_f32(vget_low_f32(bf))));
    const float64x2_t diffHi = vabsq_f64(vsubq_f64(vcvt_high_f64_f32(af), vcvt_high_f64_f32(bf)));
    const float64x2_t vMax = vdupq_n_f64(maximum);
    const uint64x2_t le = vandq_u64(vcleq_f64(diffLo, vMax), vcleq_f64(diffHi, vMax));
    if ((vgetq_lane_u64(le, 0) & vgetq_lane_u64(le, 1)) != 0ULL) [[likely]] {
        return;
    }
#elif defined(__SSE2__)
    const __m128 bf = _mm_loadu_ps(beforeRow.data());
    const __m128 af = _mm_loadu_ps(afterRow.data());
    const __m128d absMask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    const __m128d diffLo = _mm_and_pd(_mm_sub_pd(_mm_cvtps_pd(af), _mm_cvtps_pd(bf)), absMask);
    const __m128d diffHi = _mm_and_pd(
        _mm_sub_pd(_mm_cvtps_pd(_mm_movehl_ps(af, af)), _mm_cvtps_pd(_mm_movehl_ps(bf, bf))), absMask);
    const __m128d vMax = _mm_set1_pd(maximum);
    const __m128d le = _mm_and_pd(_mm_cmple_pd(diffLo, vMax), _mm_cmple_pd(diffHi, vMax));
    if (_mm_movemask_pd(le) == 3) [[likely]] {
        return;
    }
#endif
    for (size_t component = 0; component < 4U; ++component) {
        if (std::bit_cast<uint32_t>(beforeRow[component]) ==
            std::bit_cast<uint32_t>(afterRow[component])) {
            continue;
        }
        const double left = beforeRow[component];
        const double right = afterRow[component];
        if (left == right) {
            continue;
        }
        if (!std::isfinite(left) || !std::isfinite(right)) {
            continue;
        }
        const double diff = std::abs(right - left);
        // Since scale >= 1.0, fl(diff / scale) <= diff in IEEE-754 rounding.
        if (diff <= maximum) {
            continue;
        }
        const double scale =
            std::max({1.0, std::abs(left), std::abs(right)});
        maximum = std::max(maximum, diff / scale);
    }
}

double NormalizedVertexUniformDelta(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current) {
    double maximum = 0.0;
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(before)>> == 96U);
    const uint32_t activePages = ActiveVertexFloatPageMask(previous, current);
    const bool nw4cView = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    const size_t limit = std::min(before.size(), nw4cView ? size_t{0x5DU} : size_t{0x5CU});
    for (uint32_t pages = activePages & 0x003FFFFFU; pages != 0U;
         pages &= pages - 1U) {
        const size_t index = static_cast<size_t>(std::countr_zero(pages)) * 4U;
        uint32_t mask = DiffFloatRows4Mask(&before[index], &after[index]);
        while (mask != 0U) {
            const size_t k = static_cast<size_t>(std::countr_zero(mask));
            UpdateRowNormalizedDelta(before[index + k], after[index + k], maximum);
            mask &= mask - 1U;
        }
    }
    if ((activePages & (uint32_t{1U} << 22U)) != 0U &&
        !SameFloatRowBits(before[0x58U], after[0x58U])) {
        UpdateRowNormalizedDelta(before[0x58U], after[0x58U], maximum);
    }
    const size_t tailStart = nw4cView ? size_t{0x59U} : size_t{0x5AU};
    for (size_t tail = tailStart; tail < limit; ++tail) {
        if ((activePages & (uint32_t{1U} << (tail >> 2U))) != 0U &&
            !SameFloatRowBits(before[tail], after[tail])) {
            UpdateRowNormalizedDelta(before[tail], after[tail], maximum);
        }
    }
    return maximum;
}

double NormalizedVertexUniformDeltaMasked(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    const std::array<uint64_t, 2>& activeRows) noexcept {
    if ((activeRows[0] | activeRows[1]) == 0ULL) {
        return 0.0;
    }
    double maximum = 0.0;
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    for (uint64_t bits = activeRows[0]; bits != 0ULL; bits &= bits - 1ULL) {
        const size_t row = static_cast<size_t>(std::countr_zero(bits));
        if (!SameFloatRowBits(before[row], after[row])) {
            UpdateRowNormalizedDelta(before[row], after[row], maximum);
        }
    }
    for (uint64_t bits = activeRows[1]; bits != 0ULL; bits &= bits - 1ULL) {
        const size_t row = 64U + static_cast<size_t>(std::countr_zero(bits));
        if (!SameFloatRowBits(before[row], after[row])) {
            UpdateRowNormalizedDelta(before[row], after[row], maximum);
        }
    }
    return maximum;
}

inline void HashByteSpanFast(uint64_t& hash, std::span<const uint8_t> bytes) noexcept {
    constexpr uint64_t kMul1 = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t kMul2 = 0xBF58476D1CE4E5B9ULL;
    constexpr uint64_t kMul3 = 0x94D049BB133111EBULL;
    const size_t size = bytes.size();
    hash = (hash ^ size) * kMul1;
    const uint8_t* p = bytes.data();
    size_t remaining = size;
    if (remaining >= 32U) {
        uint64_t h0 = hash;
        uint64_t h1 = hash ^ kMul2;
        uint64_t h2 = hash ^ kMul3;
        uint64_t h3 = hash ^ (kMul1 ^ kMul2);
        do {
            uint64_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U;
            std::memcpy(&w0, p, 8U);
            std::memcpy(&w1, p + 8U, 8U);
            std::memcpy(&w2, p + 16U, 8U);
            std::memcpy(&w3, p + 24U, 8U);
            h0 = (h0 ^ w0) * kMul1;
            h1 = (h1 ^ w1) * kMul2;
            h2 = (h2 ^ w2) * kMul3;
            h3 = (h3 ^ w3) * kMul1;
            p += 32U;
            remaining -= 32U;
        } while (remaining >= 32U);
        hash = ((h0 ^ (h1 >> 17U)) * kMul2) ^ ((h2 ^ (h3 >> 19U)) * kMul3);
    }
    while (remaining >= 8U) {
        uint64_t w = 0U;
        std::memcpy(&w, p, 8U);
        hash = (hash ^ w) * kMul1;
        p += 8U;
        remaining -= 8U;
    }
    if (remaining != 0U) {
        uint64_t tail = 0U;
        std::memcpy(&tail, p, remaining);
        hash = (hash ^ tail) * kMul2;
    }
    hash ^= hash >> 29U;
}

uint64_t ComputeStructuralDrawIdentity(
    const Sm3dlPicaVulkanDrawPlan& plan) {
    uint64_t hash = kFnvOffset;
    HashValue(hash, plan.VertexShader.StateKey);
    HashValue(hash, plan.FragmentShader.StateKey);
    HashValue(hash, plan.Indexed);
    HashValue(hash, plan.IndicesAre16Bit);
    HashValue(hash, plan.BaseVertex);
    HashValue(hash, plan.VertexCount);
    HashValue(hash, plan.State.VertexInput.AttributeCount);
    HashValue(hash, plan.State.VertexInput.VertexOffset);
    size_t zeroLoaders = 0;
    for (const auto& loader : plan.State.VertexInput.Loaders) {
        uint64_t compLo = 0;
        uint32_t compHi = 0;
        std::memcpy(&compLo, loader.Components.data(), 8U);
        std::memcpy(&compHi, loader.Components.data() + 8U, 4U);
        if ((loader.DataOffset | loader.ByteStride | loader.ComponentCount | compHi) == 0U &&
            compLo == 0U) {
            ++zeroLoaders;
            continue;
        }
        if (zeroLoaders != 0U) {
            hash *= kFnvPrimePow18[zeroLoaders];
            zeroLoaders = 0;
        }
        HashValue(hash, loader.DataOffset);
        HashValue(hash, loader.ByteStride);
        HashValue(hash, loader.ComponentCount);
        if constexpr (std::endian::native == std::endian::little) {
            if (compLo == 0U && compHi == 0U) {
                hash *= FnvPrimePow(12U);
            } else {
                HashValue(hash, compLo);
                if (compHi == 0U) {
                    hash *= FnvPrimePow(4U);
                } else {
                    HashValue(hash, compHi);
                }
            }
        } else {
            for (const uint8_t component : loader.Components) {
                HashValue(hash, component);
            }
        }
    }
    if (zeroLoaders != 0U) {
        hash *= kFnvPrimePow18[zeroLoaders];
    }
    for (const auto& binding : plan.VertexBindings) {
        HashValue(hash, binding.Binding);
        HashValue(hash, binding.ByteStride);
        HashValue(hash, binding.InputRate);
        HashValue(hash, binding.ResolvedBytes().size());
    }
    for (const auto& attribute : plan.VertexAttributes) {
        HashValue(hash, attribute.Location);
        HashValue(hash, attribute.Binding);
        HashValue(hash, attribute.Format);
        HashValue(hash, attribute.ComponentCount);
        HashValue(hash, attribute.ByteOffset);
    }
    HashByteSpanFast(hash, plan.ResolvedIndexBytes());
    for (const auto& texture : plan.Textures) {
        HashValue(hash, texture.Slot);
        HashValue(hash, texture.State.Enabled);
        HashValue(hash, texture.State.Width);
        HashValue(hash, texture.State.Height);
        HashValue(hash, texture.State.Format);
        HashValue(hash, texture.State.Type);
        HashValue(hash, texture.State.WrapS);
        HashValue(hash, texture.State.WrapT);
        HashValue(hash, texture.State.MinLinear);
        HashValue(hash, texture.State.MagLinear);
    }
    HashValue(hash, plan.State.Framebuffer.Width);
    HashValue(hash, plan.State.Framebuffer.Height);
    HashValue(hash, plan.State.Framebuffer.ColorFormat);
    HashValue(hash, plan.State.Framebuffer.DepthFormat);
    HashValue(hash, plan.State.Framebuffer.Flipped);
    HashValue(hash, plan.State.Topology);
    return hash;
}

uint64_t ComputePipelineDrawIdentity(const Sm3dlPicaVulkanDrawPlan& plan) {
    uint64_t hash = kFnvOffset;
    HashValue(hash, plan.VertexShader.StateKey);
    HashValue(hash, plan.FragmentShader.StateKey);
    HashValue(hash, plan.Indexed);
    HashValue(hash, plan.IndicesAre16Bit);
    HashValue(hash, plan.VertexCount);
    for (const auto& binding : plan.VertexBindings) {
        HashValue(hash, binding.Binding);
        HashValue(hash, binding.ByteStride);
        HashValue(hash, binding.InputRate);
    }
    for (const auto& attribute : plan.VertexAttributes) {
        HashValue(hash, attribute.Location);
        HashValue(hash, attribute.Binding);
        HashValue(hash, attribute.Format);
        HashValue(hash, attribute.ComponentCount);
        HashValue(hash, attribute.ByteOffset);
    }
    for (const auto& texture : plan.Textures) {
        HashValue(hash, texture.Slot);
    }
    HashValue(hash, plan.State.Framebuffer.Width);
    HashValue(hash, plan.State.Framebuffer.Height);
    HashValue(hash, plan.State.Framebuffer.ColorFormat);
    HashValue(hash, plan.State.Framebuffer.DepthFormat);
    HashValue(hash, plan.State.Framebuffer.Flipped);
    HashValue(hash, plan.State.Topology);
    return hash;
}

bool HaveMatchingStructuralLayout(const Sm3dlPicaVulkanDrawPlan& previous,
                                  const Sm3dlPicaVulkanDrawPlan& current) {
    if (previous.CompositionDomain != current.CompositionDomain ||
        previous.Composition != current.Composition ||
        previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.FragmentShader.StateKey != current.FragmentShader.StateKey ||
        previous.Indexed != current.Indexed ||
        previous.IndicesAre16Bit != current.IndicesAre16Bit ||
        previous.BaseVertex != current.BaseVertex ||
        previous.VertexCount != current.VertexCount ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        previous.VertexAttributes.size() != current.VertexAttributes.size() ||
        previous.Textures.size() != current.Textures.size() ||
        previous.State.Framebuffer.Width != current.State.Framebuffer.Width ||
        previous.State.Framebuffer.Height != current.State.Framebuffer.Height ||
        previous.State.Framebuffer.ColorFormat !=
            current.State.Framebuffer.ColorFormat ||
        previous.State.Framebuffer.DepthFormat !=
            current.State.Framebuffer.DepthFormat ||
        previous.State.Framebuffer.Flipped != current.State.Framebuffer.Flipped ||
        previous.State.Topology != current.State.Topology) {
        return false;
    }
    static_assert(sizeof(Sm3dlPicaVulkanVertexAttribute) == 6U);
    if (!previous.VertexAttributes.empty()) {
        const size_t attrCount = previous.VertexAttributes.size();
        const bool sameAttrs =
            attrCount == 16U
                ? Sm3dlPicaBytesEqualFixed16<96U>(
                      previous.VertexAttributes.data(),
                      current.VertexAttributes.data())
                : std::memcmp(previous.VertexAttributes.data(),
                              current.VertexAttributes.data(),
                              attrCount * sizeof(Sm3dlPicaVulkanVertexAttribute)) == 0;
        if (!sameAttrs) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.VertexBindings.size(); ++index) {
        const auto& left = previous.VertexBindings[index];
        const auto& right = current.VertexBindings[index];
        if (left.Binding != right.Binding ||
            left.ByteStride != right.ByteStride ||
            left.InputRate != right.InputRate ||
            left.ResolvedBytes().size() != right.ResolvedBytes().size()) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.Textures.size(); ++index) {
        const auto& left = previous.Textures[index];
        const auto& right = current.Textures[index];
        if (left.Slot != right.Slot || left.State.Enabled != right.State.Enabled ||
            left.State.Width != right.State.Width || left.State.Height != right.State.Height ||
            left.State.Format != right.State.Format || left.State.Type != right.State.Type ||
            left.State.WrapS != right.State.WrapS || left.State.WrapT != right.State.WrapT ||
            left.State.MinLinear != right.State.MinLinear || left.State.MagLinear != right.State.MagLinear) {
            return false;
        }
    }
    if (!EqualIndexBytes(previous, current)) {
        return false;
    }
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, ByteStride) == 8U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, ComponentCount) == 9U);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, Components) == 10U);
    for (uint32_t bits = ActiveLoaderMask(previous, current); bits != 0U;
         bits &= bits - 1U) {
        const size_t index = static_cast<size_t>(std::countr_zero(bits));
        const auto& left = previous.State.VertexInput.Loaders[index];
        const auto& right = current.State.VertexInput.Loaders[index];
        const auto* lb = reinterpret_cast<const uint8_t*>(&left);
        const auto* rb = reinterpret_cast<const uint8_t*>(&right);
        uint64_t l0 = 0, r0 = 0, l1 = 0, r1 = 0;
        std::memcpy(&l0, lb + 8U, 8U);
        std::memcpy(&r0, rb + 8U, 8U);
        std::memcpy(&l1, lb + 14U, 8U);
        std::memcpy(&r1, rb + 14U, 8U);
        if ((static_cast<uint64_t>(left.DataOffset ^ right.DataOffset) |
             (l0 ^ r0) | (l1 ^ r1)) != 0U) {
            return false;
        }
    }
    return true;
}

bool HaveMatchingPipelineLayout(const Sm3dlPicaVulkanDrawPlan& previous,
                                const Sm3dlPicaVulkanDrawPlan& current) {
    if (previous.CompositionDomain != current.CompositionDomain ||
        previous.Composition != current.Composition ||
        previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.FragmentShader.StateKey != current.FragmentShader.StateKey ||
        previous.Indexed != current.Indexed ||
        previous.IndicesAre16Bit != current.IndicesAre16Bit ||
        previous.VertexCount != current.VertexCount ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        previous.VertexAttributes.size() != current.VertexAttributes.size() ||
        previous.Textures.size() != current.Textures.size() ||
        previous.State.Framebuffer.Width != current.State.Framebuffer.Width ||
        previous.State.Framebuffer.Height != current.State.Framebuffer.Height ||
        previous.State.Framebuffer.ColorFormat !=
            current.State.Framebuffer.ColorFormat ||
        previous.State.Framebuffer.DepthFormat !=
            current.State.Framebuffer.DepthFormat ||
        previous.State.Framebuffer.Flipped !=
            current.State.Framebuffer.Flipped ||
        previous.State.Topology != current.State.Topology) {
        return false;
    }
    static_assert(sizeof(Sm3dlPicaVulkanVertexAttribute) == 6U);
    if (!previous.VertexAttributes.empty()) {
        const size_t attrCount = previous.VertexAttributes.size();
        const bool sameAttrs =
            attrCount == 16U
                ? Sm3dlPicaBytesEqualFixed16<96U>(
                      previous.VertexAttributes.data(),
                      current.VertexAttributes.data())
                : std::memcmp(previous.VertexAttributes.data(),
                              current.VertexAttributes.data(),
                              attrCount * sizeof(Sm3dlPicaVulkanVertexAttribute)) == 0;
        if (!sameAttrs) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.VertexBindings.size(); ++index) {
        const auto& left = previous.VertexBindings[index];
        const auto& right = current.VertexBindings[index];
        if (left.Binding != right.Binding ||
            left.ByteStride != right.ByteStride ||
            left.InputRate != right.InputRate) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.Textures.size(); ++index) {
        if (previous.Textures[index].Slot != current.Textures[index].Slot) {
            return false;
        }
    }
    return true;
}

enum class VisualDrawMatchKind : uint8_t {
    StrictUnique,
    StrictOrdinal,
    StructuralOrdinal,
    PipelineOrdinal,
};

bool StrictMatchKind(VisualDrawMatchKind kind) {
    return kind == VisualDrawMatchKind::StrictUnique || kind == VisualDrawMatchKind::StrictOrdinal;
}

bool SameTextureAddresses(const Sm3dlPicaVulkanDrawPlan& previous,
                          const Sm3dlPicaVulkanDrawPlan& current) noexcept {
    if (previous.Textures.size() != current.Textures.size()) return false;
    for (size_t i = 0; i < current.Textures.size(); ++i) {
        if (previous.Textures[i].State.PhysicalAddress !=
            current.Textures[i].State.PhysicalAddress) {
            return false;
        }
    }
    return true;
}

bool IsSkeletalCharacterMesh(const Sm3dlPicaVulkanDrawPlan& draw) noexcept {
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program) return false;
    const auto& skeleton = program->Hooks.Skeleton;
    if (skeleton.Available() &&
        (draw.VertexShader.Uniforms.BooleanMask & (1U << skeleton.EnableBooleanUniform)) != 0U) {
        return true;
    }
    return program->UsesWorldProjectionRows && program->UsesAddressRegister &&
           draw.State.VertexInput.AttributeCount > 3U;
}

// A 3D static mesh whose only strict-identity change between steps is an
// animated texture swap (for example character blink/expression frames like
// MarioEye_dif.0 -> .1) falls from Strict matching to StructuralOrdinal.
// Recognise identical static VRAM geometry with a texture-address swap so
// WeakPairPolicy blends its transform smoothly instead of snapping the face
// half a step ahead of the head, while rejecting cross-object mismatches
// (such as a bumped ? block turning empty and pairing with a neighbour 100
// units away in a 3-block row).
constexpr float kStaticMeshTextureSwapMaxTranslation = 55.0F;
constexpr float kStaticMeshTextureSwapMaxSkeletalTranslation = 85.0F;
constexpr float kStaticMeshTextureSwapMaxScaleCost = 45.0F;
bool IsStaticMeshTextureSwapPair(const Sm3dlPicaVulkanDrawPlan& previous,
                                 const Sm3dlPicaVulkanDrawPlan& current,
                                 VisualDrawMatchKind kind) noexcept {
    if (kind != VisualDrawMatchKind::StructuralOrdinal) return false;
    if (!current.VertexShader.TemporalProgram ||
        !current.VertexShader.TemporalProgram->UsesWorldProjectionRows) {
        return false;
    }
    if (current.State.VertexInput.PhysicalBaseAddress == 0U ||
        previous.State.VertexInput.PhysicalBaseAddress !=
            current.State.VertexInput.PhysicalBaseAddress) {
        return false;
    }
    if (current.Indexed &&
        (current.State.VertexInput.IndexPhysicalAddress == 0U ||
         previous.State.VertexInput.IndexPhysicalAddress !=
             current.State.VertexInput.IndexPhysicalAddress)) {
        return false;
    }
    if (previous.State.VertexInput.VertexOffset !=
        current.State.VertexInput.VertexOffset) {
        return false;
    }
    for (uint32_t bits = ActiveLoaderMask(previous, current); bits != 0U;
         bits &= bits - 1U) {
        const size_t i = static_cast<size_t>(std::countr_zero(bits));
        if (previous.State.VertexInput.Loaders[i].PhysicalAddress !=
            current.State.VertexInput.Loaders[i].PhysicalAddress) {
            return false;
        }
    }
    if (previous.Textures.size() != current.Textures.size()) return false;
    return !SameTextureAddresses(previous, current);
}

struct VisualDrawMatch {
    size_t PreviousIndex = 0;
    VisualDrawMatchKind Kind = VisualDrawMatchKind::StrictUnique;
    bool Unique = false;
    bool EqualCardinality = false;
};

// A 2D flat wipe/iris draw (e.g. dynamic ring-buffered WipeRing or circular
// iris mask quad) whose per-frame dynamic VBO address/offsets rotate each step
// drops from StrictUnique to StructuralOrdinal (or pre-PipelineOrdinal dynamic
// flat match). Recognise same-texture equal-cardinality unique (or untextured
// solid-mask) flat draws while excluding PictureFont20 and MessageFont sheets
// so FlatPerVertexPositionOnly and FlatPositionRows stay 60 FPS without
// blending HUD font glyph swaps.
bool IsDynamicFlatWipePair(const Sm3dlPicaVulkanDrawPlan& previous,
                           const Sm3dlPicaVulkanDrawPlan& current,
                           const VisualDrawMatch& match) noexcept {
    if (!FlatLayerDraw(current)) return false;
    if (match.Kind != VisualDrawMatchKind::StructuralOrdinal || !match.EqualCardinality) {
        return false;
    }
    if (!SameTextureAddresses(previous, current)) return false;
    if (IsPictureFont20Texture(current)) return false;
    if (IsHudFontSheetTexture(current)) {
        if (!IsOnly128x128Texture(current) ||
            (!FlatPerVertexPositionOnly(previous, current) &&
             !IsCentered128x128UniformWipe(previous, current))) {
            return false;
        }
    }
    return match.Unique || current.Textures.empty();
}

// Equal-cardinality dynamic-VBO 2D UI draws (e.g. StageStartInfo Mario x N &
// 3 Star Medals, FileSelect cards, PhotoAlbum panels, fullscreen fades) whose
// vertex positions and UVs are byte-identical (or color-only fade diff), or
// whose Location 0 vertex positions move while all non-position attributes
// (UVs, colors, indices) remain byte-identical (excluding PictureFont20).
// Never permits UV/glyph swaps.
bool IsDynamicFlatUiPair(const Sm3dlPicaVulkanDrawPlan& previous,
                         const Sm3dlPicaVulkanDrawPlan& current,
                         const VisualDrawMatch& match) noexcept {
    if (!FlatLayerDraw(current)) return false;
    if (match.Kind != VisualDrawMatchKind::StructuralOrdinal || !match.EqualCardinality) {
        return false;
    }
    if (!SameTextureAddresses(previous, current)) return false;
    if (IsPictureFont20Texture(current)) {
        return false;
    }
    if (match.Unique && IsHudFontSheetTexture(current) && current.VertexCount > 6U) {
        return false;
    }
    return FlatSameGeometryOrColorOnly(previous, current) ||
           FlatPerVertexPositionOnly(previous, current);
}

uint64_t ComputeDynamicFlatDrawIdentity(const Sm3dlPicaVulkanDrawPlan& plan) {
    uint64_t hash = kFnvOffset;
    HashValue(hash, plan.VertexShader.StateKey);
    HashValue(hash, plan.FragmentShader.StateKey);
    HashValue(hash, plan.Indexed);
    HashValue(hash, plan.IndicesAre16Bit);
    HashValue(hash, plan.BaseVertex);
    HashValue(hash, plan.VertexCount);
    for (const auto& binding : plan.VertexBindings) {
        HashValue(hash, binding.Binding);
        HashValue(hash, binding.ByteStride);
        HashValue(hash, binding.InputRate);
        HashValue(hash, binding.ResolvedBytes().size());
    }
    for (const auto& attribute : plan.VertexAttributes) {
        HashValue(hash, attribute.Location);
        HashValue(hash, attribute.Binding);
        HashValue(hash, attribute.Format);
        HashValue(hash, attribute.ComponentCount);
        HashValue(hash, attribute.ByteOffset);
    }
    HashByteSpanFast(hash, plan.ResolvedIndexBytes());
    for (const auto& texture : plan.Textures) {
        HashValue(hash, texture.Slot);
        HashValue(hash, texture.State.Enabled);
        HashValue(hash, texture.State.Width);
        HashValue(hash, texture.State.Height);
        HashValue(hash, texture.State.Format);
        HashValue(hash, texture.State.Type);
        HashValue(hash, texture.State.WrapS);
        HashValue(hash, texture.State.WrapT);
        HashValue(hash, texture.State.MinLinear);
        HashValue(hash, texture.State.MagLinear);
        HashValue(hash, texture.State.PhysicalAddress);
    }
    HashValue(hash, plan.State.Framebuffer.Width);
    HashValue(hash, plan.State.Framebuffer.Height);
    HashValue(hash, plan.State.Framebuffer.ColorFormat);
    HashValue(hash, plan.State.Framebuffer.DepthFormat);
    HashValue(hash, plan.State.Framebuffer.Flipped);
    HashValue(hash, plan.State.Topology);
    return hash;
}

bool HaveMatchingDynamicFlatLayout(const Sm3dlPicaVulkanDrawPlan& previous,
                                   const Sm3dlPicaVulkanDrawPlan& current) {
    if (!FlatLayerDraw(previous) || !FlatLayerDraw(current)) {
        return false;
    }
    if (previous.CompositionDomain != current.CompositionDomain ||
        previous.Composition != current.Composition ||
        previous.VertexShader.StateKey != current.VertexShader.StateKey ||
        previous.FragmentShader.StateKey != current.FragmentShader.StateKey ||
        previous.Indexed != current.Indexed ||
        previous.IndicesAre16Bit != current.IndicesAre16Bit ||
        previous.BaseVertex != current.BaseVertex ||
        previous.VertexCount != current.VertexCount ||
        previous.VertexBindings.size() != current.VertexBindings.size() ||
        previous.VertexAttributes.size() != current.VertexAttributes.size() ||
        previous.Textures.size() != current.Textures.size() ||
        previous.State.Framebuffer.Width != current.State.Framebuffer.Width ||
        previous.State.Framebuffer.Height != current.State.Framebuffer.Height ||
        previous.State.Framebuffer.ColorFormat != current.State.Framebuffer.ColorFormat ||
        previous.State.Framebuffer.DepthFormat != current.State.Framebuffer.DepthFormat ||
        previous.State.Framebuffer.Flipped != current.State.Framebuffer.Flipped ||
        previous.State.Topology != current.State.Topology) {
        return false;
    }
    if (!previous.VertexAttributes.empty()) {
        const size_t attrCount = previous.VertexAttributes.size();
        const bool sameAttrs =
            attrCount == 16U
                ? Sm3dlPicaBytesEqualFixed16<96U>(
                      previous.VertexAttributes.data(),
                      current.VertexAttributes.data())
                : std::memcmp(previous.VertexAttributes.data(),
                              current.VertexAttributes.data(),
                              attrCount * sizeof(Sm3dlPicaVulkanVertexAttribute)) == 0;
        if (!sameAttrs) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.VertexBindings.size(); ++index) {
        const auto& left = previous.VertexBindings[index];
        const auto& right = current.VertexBindings[index];
        if (left.Binding != right.Binding ||
            left.ByteStride != right.ByteStride ||
            left.InputRate != right.InputRate ||
            left.ResolvedBytes().size() != right.ResolvedBytes().size()) {
            return false;
        }
    }
    for (size_t index = 0; index < previous.Textures.size(); ++index) {
        const auto& left = previous.Textures[index];
        const auto& right = current.Textures[index];
        if (left.Slot != right.Slot || left.State.Enabled != right.State.Enabled ||
            left.State.Width != right.State.Width || left.State.Height != right.State.Height ||
            left.State.Format != right.State.Format || left.State.Type != right.State.Type ||
            left.State.WrapS != right.State.WrapS || left.State.WrapT != right.State.WrapT ||
            left.State.MinLinear != right.State.MinLinear || left.State.MagLinear != right.State.MagLinear ||
            left.State.PhysicalAddress != right.State.PhysicalAddress) {
            return false;
        }
    }
    return EqualIndexBytes(previous, current);
}

struct VisualDrawMatching {
    std::vector<std::optional<VisualDrawMatch>> PreviousByCurrent;
    size_t StrictUniqueMatches = 0;
    size_t StrictOrdinalMatches = 0;
    size_t StructuralOrdinalMatches = 0;
    size_t PipelineOrdinalMatches = 0;
    size_t AmbiguousPrevious = 0;
    size_t AmbiguousCurrent = 0;
    size_t UnmatchedPrevious = 0;
    size_t UnmatchedCurrent = 0;
};

struct VisualDrawDeltaFlags {
    bool Continuous = false;
    bool VertexUniforms = false;
    // Of VertexUniforms: only the camera rows (projection c86-c89, view
    // c90-c92) are blended; every other row keeps the newer step's value.
    bool VertexUniformsCameraOnly = false;
    // Of VertexUniforms: only the rows the program's clip position is
    // computed from (a draw of the 2D layer, config/interp_flat).
    bool VertexUniformsPositionOnly = false;
    bool FragmentUniforms = false;
    bool Viewport = false;
    bool BlendConstantColor = false;
    bool LightBinding = false;
    bool PerInstanceVertex = false;
    bool PerVertex = false;
    uint32_t ChangedVertexFloatPageMask = 0x00FFFFFFU;
    std::array<uint64_t, 2> ChangedVertexFloatRows{{~0ULL, ~0ULL}};
};

// Draw identities of one frame, computed on first use (the later matching
// stages only look at the draws the earlier ones left unmatched). The storage
// belongs to the transition scratch and is kept between frames.
template <typename Identity> struct VisualIdentityValues {
    const uint64_t* Existing = nullptr;
    const Sm3dlPicaVulkanDrawPlan* Draws = nullptr;
    uint64_t* Owned = nullptr;
    uint8_t* Ready = nullptr;
    Identity Compute{};

    uint64_t operator[](size_t index) const {
        if (Existing != nullptr) {
            return Existing[index];
        }
        if (Ready[index] == 0U) {
            Owned[index] = Compute(Draws[index]);
            Ready[index] = 1U;
        }
        return Owned[index];
    }
};

struct VisualIdentityStorage {
    std::vector<uint64_t> Values;
    std::vector<uint8_t> Ready;
};

template <typename Identity>
VisualIdentityValues<Identity> ResolveVisualIdentities(const std::vector<uint64_t>& existing,
                                                       const std::vector<Sm3dlPicaVulkanDrawPlan>& draws,
                                                       Identity identity, VisualIdentityStorage& storage) {
    VisualIdentityValues<Identity> values;
    if (existing.size() == draws.size()) {
        values.Existing = existing.data();
        return values;
    }
    storage.Values.resize(draws.size());
    storage.Ready.assign(draws.size(), 0U);
    values.Draws = draws.data();
    values.Owned = storage.Values.data();
    values.Ready = storage.Ready.data();
    values.Compute = identity;
    return values;
}

// (identity, draw index): sorted, the draws of one identity are a run in
// draw order, exactly the groups the hash maps used to collect.
using VisualKeyedDraw = std::pair<uint64_t, uint32_t>;

// The native instance key, compact and without padding (it is compared as
// one array).
using VisualNativeKey = std::array<uint64_t, 13>;
static_assert(std::has_unique_object_representations_v<VisualNativeKey>);
struct VisualNativeDraw {
    VisualNativeKey Key{};
    uint32_t Index = 0;
    bool operator<(const VisualNativeDraw& other) const {
        return Key != other.Key ? Key < other.Key : Index < other.Index;
    }
};

struct VisualAlignmentCell {
    size_t Matches = 0;
    double Cost = 0.0;
    uint8_t Action = 0;
    uint8_t Unreachable = 0; // outside the band of a banded alignment
};

// Everything the matching needs per frame, kept between frames: no
// allocation once the capacities cover the scene.
struct VisualMatchingScratch {
    std::vector<uint8_t> PreviousMatched, CurrentMatched;
    std::vector<VisualKeyedDraw> PreviousKeys, CurrentKeys;
    std::vector<VisualNativeDraw> OldInstances, NewInstances;
    std::vector<VisualAlignmentCell> Cells;
    VisualIdentityStorage PreviousStrict, CurrentStrict, PreviousStructural, CurrentStructural,
        PreviousPipeline, CurrentPipeline;
};

// Ranges of equal identity in two sorted key lists, in key order. The result
// of every matching stage is independent of the order its groups are visited
// (each group touches only its own draws), so this replaces the unordered
// maps exactly.
template <typename Visit>
void ForEachCommonVisualGroup(const std::vector<VisualKeyedDraw>& previousKeys,
                              const std::vector<VisualKeyedDraw>& currentKeys, Visit visit) {
    size_t p = 0;
    size_t c = 0;
    while (c < currentKeys.size()) {
        const uint64_t key = currentKeys[c].first;
        size_t cEnd = c + 1U;
        while (cEnd < currentKeys.size() && currentKeys[cEnd].first == key) ++cEnd;
        while (p < previousKeys.size() && previousKeys[p].first < key) ++p;
        size_t pEnd = p;
        while (pEnd < previousKeys.size() && previousKeys[pEnd].first == key) ++pEnd;
        if (pEnd != p) {
            visit(std::span<const VisualKeyedDraw>(previousKeys.data() + p, pEnd - p),
                  std::span<const VisualKeyedDraw>(currentKeys.data() + c, cEnd - c));
        }
        p = pEnd;
        c = cEnd;
    }
}

template <typename PreviousIdentities, typename CurrentIdentities>
void CollectVisualKeys(size_t previousCount, size_t currentCount, const uint8_t* previousExcluded,
                       const uint8_t* previousMatched, const uint8_t* currentMatched,
                       const PreviousIdentities& previousIdentities, const CurrentIdentities& currentIdentities,
                       VisualMatchingScratch& scratch) {
    auto& previousKeys = scratch.PreviousKeys;
    auto& currentKeys = scratch.CurrentKeys;
    previousKeys.clear();
    currentKeys.clear();
    for (size_t index = 0; index < previousCount; ++index) {
        if ((previousExcluded == nullptr || previousExcluded[index] == 0U) && previousMatched[index] == 0U) {
            previousKeys.emplace_back(previousIdentities[index], static_cast<uint32_t>(index));
        }
    }
    for (size_t index = 0; index < currentCount; ++index) {
        if (currentMatched[index] == 0U) {
            currentKeys.emplace_back(currentIdentities[index], static_cast<uint32_t>(index));
        }
    }
    std::sort(previousKeys.begin(), previousKeys.end());
    std::sort(currentKeys.begin(), currentKeys.end());
}

// config/interp_stencil_place (desktop SM3DL_INTERP_STENCIL_PLACE): on
// unless it starts with 0. See PairGroupByPlace.
bool StencilPlacePairingEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_stencil_place").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_STENCIL_PLACE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/interp_place_models (desktop SM3DL_INTERP_PLACE_MODELS): the same
// pairing by place for groups of equal 3D scene draws that are not stencil
// draws. Special 2-1 (course 0x51): the near clouds are equal draws that the
// game sorts by distance (they are blended), so their order changes as the
// camera moves; paired by order, the half-way picture drew one cloud between
// two places, hard-edged and cutting into a platform (Linux picture 3375,
// steps 1685/1686; gone with strict-order pairs dropped). On unless it starts
// with 0.
bool ModelPlacePairingEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_place_models").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_PLACE_MODELS");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}
constexpr size_t kPlacePairingMaxGroup = 128U;

// config/interp_place_final (desktop SM3DL_INTERP_PLACE_FINAL; on unless it
// starts with 0, since the course sweeps sw84on/sw84off): after every other tier, each draw
// still without a partner takes the closest free draw of the same structure
// in the step before (BuildVisualDrawMatching). B48, World 6-1 on Linux (2026-12-06): 2600 of the 3886 draws left
// unpaired in steady play had a free draw of the same structure in the step
// before; unpaired, they move 30 times a second in a 60-a-second picture.
bool PlaceFinalPairingEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_place_final").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_PLACE_FINAL");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/interp_place_jump (desktop SM3DL_INTERP_PLACE_JUMP; on unless it
// starts with 0), two rules found with the course sweep of 2026-12-01:
// - PairGroupByPlace also takes groups whose differing rows are a long run
//   (several matrices in a row): the first matrix of the run is the place.
// - A paired draw whose place jumps by more than kPlaceMaxThreshold between
//   the two steps, and did not move alike in the step before, is not
//   blended across the jump (MeasurePairMove, PlaceMoveHistory).
bool PlaceJumpRulesEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_place_jump").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_PLACE_JUMP");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}
bool LongRunPlaceEnabled() { return PlaceJumpRulesEnabled(); }

// Pairing equal draws by their place in the world.
//
// Shadow volumes of Super Mario 3D Land: every block's volume is the same
// mesh drawn by the same program with the same state, so one group of equal
// draws holds one volume per block (one group for the pass that adds stencil
// marks, one for the pass that removes them). The game changes their order as
// blocks come into and leave the view. Paired by order, an in-between picture
// blended one block's volume with another block's (title screen, 2026-11-30:
// pairs 84 to 14,600 units apart; for one picture the shadows on the wall
// vanished, became streaks, or darkened the blocks themselves, several times a
// second while the camera flies past). Equal see-through models have the same
// fault: the game sorts them by distance (the near clouds of Special 2-1).
//
// The place of a draw: the first run of one to three consecutive rows that
// differ inside the group, inside three rows whose 3x3 part can be inverted
// (blocks: c3-c5, camera x model, all three rows or one when the blocks are in
// a line; Mario's shadow pieces: c25-c27, the world matrix, while c3-c5 differ
// too but have no 3x3 part). Those rows are either in view space or in world
// space; the group takes the reading under which the previous step's draws
// are closer (view space is taken back to world space with the frame's view
// rows c90-c92). The order rule stays when every pair it makes is within the
// group's threshold (four times the median of each draw's closest distance,
// kPlaceMinThreshold to kPlaceMaxThreshold). Else the closest pairs within
// the threshold are taken first, and a draw with none stays unpaired (drawn
// with the newer step's values, as an unpaired draw is). Both passes of a
// shadow volume have the same rows, so they get the same pairs and their
// marks still cancel. Returns false when the group does not have that shape
// or the order rule stays.
//
// Rows that are not a transform (colours, texture matrices) have small
// values: every distance is then under kPlaceMinThreshold and the order rule
// stays.
constexpr float kPlaceMinThreshold = 24.0F;
constexpr float kPlaceMaxThreshold = 200.0F;
constexpr float kPlaceLinearWeight = 50.0F;
// Pure rotation (equal scale) breaks ties for co-located draws without pushing
// an in-place 180-degree yaw turn (e.g. a Goomba turning around or a spinning
// coin/dandelion) over kPlaceMinThreshold or making it appear further away than
// a neighbouring enemy/coin 70-100 units away. Scale mismatches keep full weight.
constexpr float kPlaceRotationWeight = 8.0F;
struct DrawPlace {
    std::array<float, 3> Translation{};
    std::array<float, 9> Linear{};
    float LinearNorm = 0.0F;
};
// A float that is a number and under 2^60 in size, tested on its bits: the
// Switch build compiles this file with -ffast-math, which may fold
// std::isfinite to true.
bool PlainFloat(float value) noexcept {
    const uint32_t exponent = (std::bit_cast<uint32_t>(value) >> 23U) & 0xFFU;
    return exponent < 127U + 60U;
}
// world = Inverse * (rows - Translation) for a view [R | t]; the identity for
// rows that are world rows already.
struct PlaceView {
    std::array<float, 9> Inverse{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    std::array<float, 3> Translation{};
};
std::optional<PlaceView> InvertPlaceView(const VisualViewRows& v) {
    for (const auto& row : v)
        for (const float value : row)
            if (!PlainFloat(value)) return std::nullopt;
    const float a = v[0][0], b = v[0][1], c = v[0][2];
    const float d = v[1][0], e = v[1][1], f = v[1][2];
    const float g = v[2][0], h = v[2][1], i = v[2][2];
    const float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!(std::abs(det) > 1.0e-6F)) return std::nullopt;
    PlaceView view;
    view.Inverse = {(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
                    (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
                    (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det};
    view.Translation = {v[0][3], v[1][3], v[2][3]};
    return view;
}
// rows: a 3x4 matrix [L | t] already in world space (identity view).
bool MatrixPlaceWorld(const std::array<float, 4>* rows, DrawPlace& place) noexcept {
    float norm = 0.0F;
    for (size_t row = 0; row < 3U; ++row) {
        const float tx = rows[row][3];
        if (!PlainFloat(tx)) return false;
        place.Translation[row] = tx;
        for (size_t column = 0; column < 3U; ++column) {
            const float value = rows[row][column];
            if (!PlainFloat(value)) return false;
            place.Linear[row * 3U + column] = value;
            norm += value * value;
        }
    }
    place.LinearNorm = std::sqrt(norm);
    return PlainFloat(place.LinearNorm);
}
// rows: a 3x4 matrix [L | t].
bool MatrixPlace(const std::array<float, 4>* rows, const PlaceView& view, DrawPlace& place) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column)
            if (!PlainFloat(rows[row][column])) return false;
    const auto& inv = view.Inverse;
    const float shifted[3] = {rows[0][3] - view.Translation[0], rows[1][3] - view.Translation[1],
                              rows[2][3] - view.Translation[2]};
    float norm = 0.0F;
    for (size_t row = 0; row < 3U; ++row) {
        place.Translation[row] =
            inv[row * 3U + 0U] * shifted[0] + inv[row * 3U + 1U] * shifted[1] + inv[row * 3U + 2U] * shifted[2];
        if (!PlainFloat(place.Translation[row])) return false;
        for (size_t column = 0; column < 3U; ++column) {
            const float value = inv[row * 3U + 0U] * rows[0][column] + inv[row * 3U + 1U] * rows[1][column] +
                                inv[row * 3U + 2U] * rows[2][column];
            place.Linear[row * 3U + column] = value;
            norm += value * value;
        }
    }
    place.LinearNorm = std::sqrt(norm);
    return PlainFloat(place.LinearNorm);
}
float PlaceCostParts(const DrawPlace& x, const DrawPlace& y,
                     float* outTranslationDist = nullptr,
                     float* outScaleCost = nullptr,
                     float* outRotCost = nullptr) noexcept {
    float distance = 0.0F;
    for (size_t k = 0; k < 3U; ++k) {
        const float d = x.Translation[k] - y.Translation[k];
        distance += d * d;
    }
    float linear = 0.0F;
    for (size_t k = 0; k < 9U; ++k) {
        const float d = x.Linear[k] - y.Linear[k];
        linear += d * d;
    }
    const float dist = std::sqrt(distance);
    const float scale = 0.5F * (x.LinearNorm + y.LinearNorm) + 1.0e-6F;
    const float linearRatio = std::sqrt(linear) / scale;
    const float scaleDiff = std::abs(x.LinearNorm - y.LinearNorm) / scale;
    const float rotDiff = std::max(0.0F, linearRatio - scaleDiff);
    const float scaleCost = kPlaceLinearWeight * scaleDiff;
    const float rotCost = kPlaceRotationWeight * rotDiff;
    if (outTranslationDist != nullptr) *outTranslationDist = dist;
    if (outScaleCost != nullptr) *outScaleCost = scaleCost;
    if (outRotCost != nullptr) *outRotCost = rotCost;
    return dist + scaleCost + rotCost;
}
float PlaceCost(const DrawPlace& x, const DrawPlace& y) {
    return PlaceCostParts(x, y);
}

// A paired draw of the 3D scene whose place jumps between the two steps: a
// flip panel of World 6-3 is one draw that stands somewhere else after a
// flip (about 900 units away in one step); blended, it was drawn in mid-air
// between the two places for one picture. The place: the first run of rows
// that changed between the two steps, its first three rows when their 3x3
// part can be inverted, read as world rows and as view rows (taken back to
// world space with each step's view rows); the smaller cost counts, so a
// moving camera alone is never a jump. Over kPlaceMaxThreshold (two blocks
// in a thirtieth of a second, or more), and when the draw did not move
// alike in the step before (PlaceMoveHistory), the pair is treated like a
// pair made by order: only its camera rows are blended. A turn of the 3x3
// part alone costs at most 100.
// The float uniform rows (bit n of word n / 64) that the code reachable from
// a draw's entry point reads, following the draw's boolean uniforms through
// IFU, CALLU and JMPU (both ways through the conditions that depend on a
// compare). A row read through an address register counts as its base row.
// The NW4C model shader of Super Mario 3D Land is one program for rigid and
// skinned models: which matrices a draw reads depends on its booleans.
using RowMask = std::array<uint64_t, 2>;
struct DrawUniformReads {
    static constexpr size_t kMaxIndexedBranchPcs = 8U;
    RowMask Direct{};
    RowMask Indexed{};
    uint16_t MovaAttrMask = 0U;
    uint16_t DiscreteAttrMask = 0U;
    uint16_t IndexedAttrMask = 0U;
    uint8_t IndexedBranchCount = 0U;
    bool HasLoop = false;
    bool IndexedBranchOverflow = false;
    std::array<uint16_t, kMaxIndexedBranchPcs> IndexedBranchPcs{};

    void AddIndexedBranch(uint32_t pc, uint16_t ctrlAttrs) noexcept {
        IndexedAttrMask |= ctrlAttrs;
        if (pc > 0xFFFFU) {
            IndexedBranchOverflow = true;
            return;
        }
        const uint16_t pc16 = static_cast<uint16_t>(pc);
        for (uint8_t i = 0U; i < IndexedBranchCount; ++i) {
            if (IndexedBranchPcs[i] == pc16) return;
        }
        if (IndexedBranchCount >= kMaxIndexedBranchPcs) {
            IndexedBranchOverflow = true;
            return;
        }
        IndexedBranchPcs[IndexedBranchCount++] = pc16;
    }
};
struct WalkTaintState {
    std::array<uint16_t, 16> Temp{};
    uint16_t Mova = 0U;
    uint16_t Cmp = 0U;
};
struct WalkVisitState {
    uint8_t Count = 0U;
    uint16_t Ctrl = 0U;
    uint16_t Mova = 0U;
    uint16_t Cmp = 0U;
    std::array<uint16_t, 16> Temp{};
};
bool BranchBodyHasIndexedOp(const std::vector<uint32_t>& words, size_t start, size_t limit,
                            uint32_t booleans, int depth) noexcept {
    if (depth >= 12) return true;
    limit = std::min(limit, words.size());
    for (size_t offset = start; offset < limit;) {
        const uint32_t word = words[offset];
        const uint32_t opcode = word >> 26U;
        if (opcode == 0x12U || opcode == 0x20U || opcode == 0x22U ||
            opcode == 0x23U || opcode == 0x29U) {
            return true;
        }
        const size_t destination = (word >> 10U) & 0xFFFU;
        const size_t count = word & 0xFFU;
        const bool boolean = (booleans >> ((word >> 22U) & 0xFU)) & 1U;
        if (opcode >= 0x30U) {
            if (((word >> 22U) & 3U) != 0U) return true;
        } else if (opcode == 0x2EU || opcode == 0x2FU ||
                   (opcode >= 0x18U && opcode <= 0x1BU) || opcode <= 0x13U) {
            if (((word >> 19U) & 3U) != 0U) return true;
        } else if (opcode == 0x24U || opcode == 0x25U || (opcode == 0x26U && boolean)) {
            if (BranchBodyHasIndexedOp(words, destination, destination + count, booleans, depth + 1)) {
                return true;
            }
        } else if (opcode == 0x27U || opcode == 0x28U) {
            if (opcode == 0x28U) {
                if (BranchBodyHasIndexedOp(words, offset + 1U, destination, booleans, depth + 1) ||
                    BranchBodyHasIndexedOp(words, destination, destination + count, booleans, depth + 1)) {
                    return true;
                }
            } else if (boolean) {
                if (BranchBodyHasIndexedOp(words, offset + 1U, destination, booleans, depth + 1)) {
                    return true;
                }
            } else {
                if (BranchBodyHasIndexedOp(words, destination, destination + count, booleans, depth + 1)) {
                    return true;
                }
            }
            offset = destination + count;
            continue;
        } else if (opcode == 0x2CU) {
            if (!(destination > offset && destination <= limit)) return true;
            if (BranchBodyHasIndexedOp(words, offset + 1U, destination, booleans, depth + 1)) {
                return true;
            }
            offset = destination;
            continue;
        } else if (opcode == 0x2DU) {
            if (boolean == ((count & 1U) == 0U)) {
                if (destination <= offset || destination >= limit) return true;
                offset = destination;
                continue;
            }
        }
        ++offset;
    }
    return false;
}
void WalkProgramRows(const std::vector<uint32_t>& words, size_t start, size_t limit, uint32_t booleans,
                     std::vector<WalkVisitState>& visited, DrawUniformReads& reads,
                     WalkTaintState& taint, uint16_t ctrlTaint, bool& ended, int depth) {
    if (depth >= 16) {
        reads.HasLoop = true;
        return;
    }
    const auto regTaint = [&](uint32_t source, uint32_t addrReg) noexcept -> uint16_t {
        if (source < 0x10U) return static_cast<uint16_t>(1U << source);
        if (source < 0x20U) return taint.Temp[source - 0x10U];
        if (addrReg == 3U) {
            reads.HasLoop = true;
            return 0U;
        }
        return addrReg != 0U ? taint.Mova : 0U;
    };
    const auto writeDst = [&](uint32_t dst, uint16_t mask) noexcept {
        if (dst >= 0x10U && dst < 0x20U) {
            taint.Temp[dst - 0x10U] |= mask;
        }
    };
    const auto mark = [&](uint32_t source, uint32_t addrReg) noexcept {
        if (source >= 0x20U && source < 0x20U + 96U) {
            const uint32_t row = source - 0x20U;
            const uint64_t bit = uint64_t{1} << (row & 63U);
            reads.Direct[row >> 6U] |= bit;
            if (addrReg != 0U) {
                reads.Indexed[row >> 6U] |= bit;
                if (addrReg == 3U) {
                    reads.HasLoop = true;
                } else {
                    const uint16_t mask = static_cast<uint16_t>(taint.Mova | ctrlTaint);
                    reads.MovaAttrMask |= mask;
                    reads.DiscreteAttrMask |= mask;
                }
            }
        }
    };
    limit = std::min(limit, words.size());
    for (size_t offset = start; offset < limit && !ended;) {
        auto& visit = visited[offset];
        if (visit.Count != 0U) {
            uint16_t diff = static_cast<uint16_t>((ctrlTaint & ~visit.Ctrl) |
                                                  (taint.Mova & ~visit.Mova) |
                                                  (taint.Cmp & ~visit.Cmp));
            for (size_t i = 0; i < 16U; ++i) {
                diff |= static_cast<uint16_t>(taint.Temp[i] & ~visit.Temp[i]);
            }
            if (diff == 0U) return;
            if (visit.Count >= 4U) {
                reads.HasLoop = true;
                return;
            }
        }
        ++visit.Count;
        visit.Ctrl |= ctrlTaint;
        visit.Mova |= taint.Mova;
        visit.Cmp |= taint.Cmp;
        for (size_t i = 0; i < 16U; ++i) visit.Temp[i] |= taint.Temp[i];

        const uint32_t word = words[offset];
        const uint32_t opcode = word >> 26U;
        if (opcode == 0x22U) {  // END
            ended = true;
            return;
        }
        const size_t destination = (word >> 10U) & 0xFFFU;
        const size_t count = word & 0xFFU;
        const bool boolean = (booleans >> ((word >> 22U) & 0xFU)) & 1U;
        if (opcode >= 0x38U) {  // MAD
            const uint32_t dst = (word >> 24U) & 0x1FU;
            const uint32_t addr = (word >> 22U) & 3U;
            const uint32_t s1 = (word >> 17U) & 0x1FU;
            const uint32_t s2 = (word >> 10U) & 0x7FU;
            const uint32_t s3 = (word >> 5U) & 0x1FU;
            mark(s2, addr);
            writeDst(dst, static_cast<uint16_t>(regTaint(s1, 0U) | regTaint(s2, addr) | regTaint(s3, 0U) | ctrlTaint));
        } else if (opcode >= 0x30U) {  // MADI
            const uint32_t dst = (word >> 24U) & 0x1FU;
            const uint32_t addr = (word >> 22U) & 3U;
            const uint32_t s1 = (word >> 17U) & 0x1FU;
            const uint32_t s2 = (word >> 12U) & 0x1FU;
            const uint32_t s3 = (word >> 5U) & 0x7FU;
            mark(s3, addr);
            writeDst(dst, static_cast<uint16_t>(regTaint(s1, 0U) | regTaint(s2, 0U) | regTaint(s3, addr) | ctrlTaint));
        } else if (opcode == 0x2EU || opcode == 0x2FU) {  // CMP
            const uint32_t addr = (word >> 19U) & 3U;
            const uint32_t s1 = (word >> 12U) & 0x7FU;
            const uint32_t s2 = (word >> 7U) & 0x1FU;
            mark(s1, addr);
            taint.Cmp |= static_cast<uint16_t>(regTaint(s1, addr) | regTaint(s2, 0U) | ctrlTaint);
        } else if (opcode >= 0x18U && opcode <= 0x1BU) {  // inverted formats: source 2
            const uint32_t dst = (word >> 21U) & 0x1FU;
            const uint32_t addr = (word >> 19U) & 3U;
            const uint32_t s1 = (word >> 14U) & 0x1FU;
            const uint32_t s2 = (word >> 7U) & 0x7FU;
            mark(s2, addr);
            writeDst(dst, static_cast<uint16_t>(regTaint(s1, 0U) | regTaint(s2, addr) | ctrlTaint));
        } else if (opcode <= 0x13U) {
            const uint32_t dst = (word >> 21U) & 0x1FU;
            const uint32_t addr = (word >> 19U) & 3U;
            const uint32_t s1 = (word >> 12U) & 0x7FU;
            const uint32_t s2 = (word >> 7U) & 0x1FU;
            mark(s1, addr);
            const bool binary = opcode == 0x00U || opcode == 0x01U || opcode == 0x02U || opcode == 0x03U ||
                                opcode == 0x04U || opcode == 0x08U || opcode == 0x09U || opcode == 0x0AU ||
                                opcode == 0x0CU || opcode == 0x0DU;
            const uint16_t srcMask = static_cast<uint16_t>(regTaint(s1, addr) | (binary ? regTaint(s2, 0U) : 0U) | ctrlTaint);
            if (opcode == 0x12U) {  // MOVA
                taint.Mova |= srcMask;
                reads.MovaAttrMask |= taint.Mova;
                reads.DiscreteAttrMask |= taint.Mova;
            } else {
                writeDst(dst, srcMask);
            }
        } else if (opcode == 0x20U || opcode == 0x23U || opcode == 0x29U) {  // BREAK, BREAKC, LOOP
            reads.HasLoop = true;
        } else if (opcode == 0x24U || opcode == 0x25U || (opcode == 0x26U && boolean)) {  // CALL, CALLC, CALLU
            bool calleeEnded = false;
            const uint16_t childCtrl = opcode == 0x25U ? static_cast<uint16_t>(ctrlTaint | taint.Cmp) : ctrlTaint;
            if (opcode == 0x25U) {
                reads.DiscreteAttrMask |= childCtrl;
                if (BranchBodyHasIndexedOp(words, destination, destination + count, booleans, 0)) {
                    reads.AddIndexedBranch(static_cast<uint32_t>(offset), childCtrl);
                }
            }
            WalkProgramRows(words, destination, destination + count, booleans, visited, reads, taint, childCtrl,
                            calleeEnded, depth + 1);
        } else if (opcode == 0x27U || opcode == 0x28U) {  // IFU, IFC
            const uint16_t childCtrl = opcode == 0x28U ? static_cast<uint16_t>(ctrlTaint | taint.Cmp) : ctrlTaint;
            if (opcode == 0x28U) {
                reads.DiscreteAttrMask |= childCtrl;
                if (BranchBodyHasIndexedOp(words, offset + 1U, destination, booleans, 0) ||
                    BranchBodyHasIndexedOp(words, destination, destination + count, booleans, 0)) {
                    reads.AddIndexedBranch(static_cast<uint32_t>(offset), childCtrl);
                }
                WalkTaintState thenTaint = taint;
                WalkTaintState elseTaint = taint;
                bool thenEnded = false;
                bool elseEnded = false;
                WalkProgramRows(words, offset + 1U, destination, booleans, visited, reads, thenTaint, childCtrl,
                                thenEnded, depth + 1);
                WalkProgramRows(words, destination, destination + count, booleans, visited, reads, elseTaint, childCtrl,
                                elseEnded, depth + 1);
                taint.Mova |= static_cast<uint16_t>(thenTaint.Mova | elseTaint.Mova);
                taint.Cmp |= static_cast<uint16_t>(thenTaint.Cmp | elseTaint.Cmp);
                for (size_t i = 0; i < 16U; ++i) {
                    taint.Temp[i] |= static_cast<uint16_t>(thenTaint.Temp[i] | elseTaint.Temp[i]);
                }
            } else {
                bool branchEnded = false;
                if (boolean) {
                    WalkProgramRows(words, offset + 1U, destination, booleans, visited, reads, taint, childCtrl,
                                    branchEnded, depth + 1);
                } else {
                    WalkProgramRows(words, destination, destination + count, booleans, visited, reads, taint, childCtrl,
                                    branchEnded, depth + 1);
                }
            }
            offset = destination + count;
            continue;
        } else if (opcode == 0x2CU) {  // JMPC: both ways
            const uint16_t childCtrl = static_cast<uint16_t>(ctrlTaint | taint.Cmp);
            reads.DiscreteAttrMask |= childCtrl;
            if (!(destination > offset && destination <= limit) ||
                BranchBodyHasIndexedOp(words, offset + 1U, destination, booleans, 0)) {
                reads.AddIndexedBranch(static_cast<uint32_t>(offset), childCtrl);
            }
            bool branchEnded = false;
            WalkTaintState jumpTaint = taint;
            WalkProgramRows(words, destination, limit, booleans, visited, reads, jumpTaint, childCtrl,
                            branchEnded, depth + 1);
            taint.Mova |= jumpTaint.Mova;
            taint.Cmp |= jumpTaint.Cmp;
            for (size_t i = 0; i < 16U; ++i) taint.Temp[i] |= jumpTaint.Temp[i];
        } else if (opcode == 0x2DU) {  // JMPU; bit 0 of the count inverts the test
            if (boolean == ((count & 1U) == 0U)) {
                offset = destination;
                continue;
            }
        }
        ++offset;
    }
}

// Memo per program, entry point and booleans (a handful of each per scene).
// Zero masks: unknown (no program words).
DrawUniformReads UniformReadsByDraw(const Sm3dlPicaVulkanDrawPlan& draw) {
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || !program->ProgramWords || program->ProgramWords->empty()) return {};
    struct Entry {
        std::shared_ptr<const std::vector<uint32_t>> Words;  // kept alive: the pointer is the key
        uint32_t MainOffset;
        uint32_t Booleans;
        DrawUniformReads Reads;
    };
    struct L1Slot {
        const std::vector<uint32_t>* Words = nullptr;
        uint32_t MainOffset = 0U;
        uint32_t Booleans = 0U;
        DrawUniformReads Reads{};
    };
    static thread_local std::vector<Entry> memo;
    static thread_local std::array<L1Slot, 16> l1{};
    const auto* wordsPtr = program->ProgramWords.get();
    const uint32_t mainOffset = program->MainOffset;
    const uint32_t booleans = draw.VertexShader.Uniforms.BooleanMask;
    const size_t l1Idx =
        ((reinterpret_cast<uintptr_t>(wordsPtr) >> 4U) ^
         (static_cast<uintptr_t>(mainOffset) * 31U) ^
         static_cast<uintptr_t>(booleans)) & 15U;
    auto& slot = l1[l1Idx];
    if (slot.Words == wordsPtr && slot.MainOffset == mainOffset &&
        slot.Booleans == booleans) [[likely]] {
        return slot.Reads;
    }
    for (const auto& entry : memo) {
        if (entry.Words.get() == wordsPtr && entry.MainOffset == mainOffset &&
            entry.Booleans == booleans) {
            slot = {wordsPtr, mainOffset, booleans, entry.Reads};
            return entry.Reads;
        }
    }
    if (memo.size() >= 96U) {
        memo.clear();
        l1 = {};
    }
    DrawUniformReads reads{};
    static thread_local std::vector<WalkVisitState> visited;
    visited.assign(program->ProgramWords->size(), WalkVisitState{});
    WalkTaintState taint{};
    bool ended = false;
    WalkProgramRows(*program->ProgramWords, mainOffset, program->ProgramWords->size(), booleans, visited,
                    reads, taint, 0U, ended, 0);
    memo.push_back({program->ProgramWords, mainOffset, booleans, reads});
    slot = {wordsPtr, mainOffset, booleans, reads};
    return reads;
}

RowMask RowsReadByDraw(const Sm3dlPicaVulkanDrawPlan& draw) {
    return UniformReadsByDraw(draw).Direct;
}

bool DrawExecutesIndexedReads(const Sm3dlPicaVulkanDrawPlan& draw) {
    const DrawUniformReads reads = UniformReadsByDraw(draw);
    const bool known = (reads.Direct[0] | reads.Direct[1] |
                        reads.Indexed[0] | reads.Indexed[1]) != 0ULL;
    return !known || (reads.Indexed[0] | reads.Indexed[1]) != 0ULL;
}

// One vertex attribute of a draw, located and bounds-checked once: shared by
// NW4C skinned vertex-anchor extraction, CmbPaletteSlots, and skeleton slot scans.
struct VisualAttributeReader {
    const uint8_t* Bytes = nullptr;
    size_t Records = 0;
    size_t Stride = 0;
    size_t Offset = 0;
    size_t ComponentSize = 0;
    Sm3dlPicaVertexFormat Format = Sm3dlPicaVertexFormat::Float;
    bool PerInstance = false;

    // False where the per-read checks (missing binding, zero stride, an
    // attribute outside its record) would refuse every read.
    bool Bind(const Sm3dlPicaVulkanDrawPlan& plan, const Sm3dlPicaVulkanVertexAttribute& attribute) noexcept {
        const auto* binding = FindVertexBinding(plan, attribute.Binding);
        if (!binding || !binding->ByteStride) return false;
        const size_t size = VertexFormatByteSize(attribute.Format);
        if (!size || attribute.ByteOffset > binding->ByteStride ||
            size * attribute.ComponentCount > binding->ByteStride - attribute.ByteOffset) return false;
        const auto bytes = binding->ResolvedBytes();
        Bytes = bytes.data();
        Stride = binding->ByteStride;
        Records = bytes.size() / Stride;
        Offset = attribute.ByteOffset;
        ComponentSize = size;
        Format = attribute.Format;
        PerInstance = binding->InputRate == Sm3dlPicaVertexInputRate::PerInstance;
        return true;
    }

    // False when the record is outside the binding's bytes.
    bool Read(size_t vertex, size_t component, float& value) const noexcept {
        const size_t record = PerInstance ? 0 : vertex;
        if (record >= Records) return false;
        const uint8_t* at = Bytes + record * Stride + Offset + component * ComponentSize;
        switch (Format) {
        case Sm3dlPicaVertexFormat::UnsignedByte: value = float(*at); return true;
        case Sm3dlPicaVertexFormat::SignedByte: value = float(static_cast<int8_t>(*at)); return true;
        case Sm3dlPicaVertexFormat::SignedShort: {
            int16_t raw; std::memcpy(&raw, at, 2); value = float(raw); return true;
        }
        case Sm3dlPicaVertexFormat::Float: std::memcpy(&value, at, 4); return true;
        }
        return false;
    }
};

// Transforms a model-space anchor point through a DrawPlace [L | t] so that
// skinning matrices M_skin = M_world * M_invBind evaluate at the mesh's actual
// vertices rather than the model origin, cancelling the phantom lever-arm
// translation -R_world * R_invBind * t_bind when a distal bone rotates.
bool ApplyDrawPlaceAnchor(DrawPlace& place, const std::array<float, 3>& anchor) noexcept {
    std::array<float, 3> shifted{};
    for (size_t r = 0U; r < 3U; ++r) {
        const float value =
            place.Translation[r] +
            place.Linear[r * 3U + 0U] * anchor[0] +
            place.Linear[r * 3U + 1U] * anchor[1] +
            place.Linear[r * 3U + 2U] * anchor[2];
        if (!PlainFloat(value)) return false;
        shifted[r] = value;
    }
    place.Translation = shifted;
    return true;
}

// Cached model-space vertex anchor for an NW4C indexed bone-palette draw
// (minIndexedRow == 25) evaluated at `matrixStartRow` (25 + 3 * slot).
// Prefers the centroid of vertices driven by `targetSlot` (via Skeleton hooks
// when available, or primary bone index component 0 from MovaAttrMask to avoid
// zero-padded unused influence slots), falling back to the draw's position
// centroid. Returns nullopt when the draw has no readable position bytes.
std::optional<std::array<float, 3>> Nw4cSkinnedVertexAnchor(
    const Sm3dlPicaVulkanDrawPlan& plan,
    size_t matrixStartRow,
    const DrawUniformReads& reads) noexcept {
    if (matrixStartRow < 25U || ((matrixStartRow - 25U) % 3U) != 0U ||
        plan.VertexCount == 0U || plan.VertexAttributes.empty() ||
        plan.VertexBindings.empty()) {
        return std::nullopt;
    }
    const size_t targetSlot = (matrixStartRow - 25U) / 3U;
    const auto& prog = plan.VertexShader.TemporalProgram;
    if (plan.SkinnedAnchorCache.Computed &&
        plan.SkinnedAnchorCache.TargetSlot == static_cast<uint16_t>(targetSlot)) {
        if (!plan.SkinnedAnchorCache.HasValue) {
            return std::nullopt;
        }
        return plan.SkinnedAnchorCache.Anchor;
    }
    const auto storePlanCache = [&](const std::optional<std::array<float, 3>>& result) noexcept
        -> std::optional<std::array<float, 3>> {
        plan.SkinnedAnchorCache.Computed = true;
        plan.SkinnedAnchorCache.TargetSlot = static_cast<uint16_t>(targetSlot);
        plan.SkinnedAnchorCache.HasValue = result.has_value();
        plan.SkinnedAnchorCache.Anchor = result.value_or(std::array<float, 3>{});
        return result;
    };

    const uint8_t posLoc =
        (prog && prog->Hooks.Transform.Available())
            ? prog->Hooks.Transform.PositionInputRegister
            : uint8_t{0U};
    const auto findAttr = [&](uint8_t loc) noexcept -> const Sm3dlPicaVulkanVertexAttribute* {
        for (const auto& attr : plan.VertexAttributes) {
            if (attr.Location == loc) return &attr;
        }
        return nullptr;
    };
    const auto* posAttr = findAttr(posLoc);
    if (posAttr == nullptr || posAttr->ComponentCount < 3U) {
        return storePlanCache(std::nullopt);
    }
    const auto* posBinding = FindVertexBinding(plan, posAttr->Binding);
    if (posBinding == nullptr || posBinding->ByteStride == 0U) {
        return storePlanCache(std::nullopt);
    }

    float posScale = 1.0F;
    if (prog && prog->Hooks.Surface.SkinnedPositionScale.Available()) {
        const auto& sc = prog->Hooks.Surface.SkinnedPositionScale;
        const float s = plan.VertexShader.Uniforms.Floats[sc.Uniform][sc.Component];
        if (PlainFloat(s) && s != 0.0F) {
            posScale = s;
        }
    }

    const Sm3dlPicaVulkanVertexAttribute* idxAttr = nullptr;
    const Sm3dlPicaVulkanVertexAttribute* weightAttr = nullptr;
    bool useSkeletonHooks = false;
    uint8_t activeInfluenceMask = 1U;
    float boneIndexScale = 1.0F;
    if (prog && prog->Hooks.Skeleton.Available() &&
        prog->Hooks.Surface.BoneIndexScale.Available() &&
        prog->Hooks.Skeleton.EnableBooleanUniform < 16U &&
        (plan.VertexShader.Uniforms.BooleanMask &
         (uint32_t{1U} << prog->Hooks.Skeleton.EnableBooleanUniform)) != 0U) {
        const auto& skel = prog->Hooks.Skeleton;
        const auto& surf = prog->Hooks.Surface;
        const float idxScale =
            plan.VertexShader.Uniforms.Floats[surf.BoneIndexScale.Uniform]
                                             [surf.BoneIndexScale.Component];
        if (PlainFloat(idxScale) && idxScale > 0.0F) {
            idxAttr = findAttr(skel.BoneIndexInputRegister);
            if (idxAttr != nullptr && idxAttr->ComponentCount >= 1U) {
                useSkeletonHooks = true;
                boneIndexScale = idxScale;
                const bool multi =
                    skel.MultipleInfluenceBooleanUniform < 16U &&
                    (plan.VertexShader.Uniforms.BooleanMask &
                     (uint32_t{1U} << skel.MultipleInfluenceBooleanUniform)) != 0U;
                if (multi) {
                    const uint8_t maxInf = std::min<uint8_t>(4U, skel.MaximumInfluences);
                    if (maxInf >= 2U) activeInfluenceMask |= 2U;
                    for (uint8_t i = 2U; i < maxInf; ++i) {
                        if (surf.InfluenceCount.Available() &&
                            surf.AdditionalInfluenceThresholds[i - 2U].Available()) {
                            const float c =
                                plan.VertexShader.Uniforms.Floats[surf.InfluenceCount.Uniform]
                                                                 [surf.InfluenceCount.Component];
                            const auto& thr = surf.AdditionalInfluenceThresholds[i - 2U];
                            const float t =
                                plan.VertexShader.Uniforms.Floats[thr.Uniform][thr.Component];
                            if (PlainFloat(c) && PlainFloat(t) && t <= c) {
                                activeInfluenceMask |= static_cast<uint8_t>(1U << i);
                            }
                        } else {
                            activeInfluenceMask |= static_cast<uint8_t>(1U << i);
                        }
                    }
                    weightAttr = findAttr(skel.BoneWeightInputRegister);
                }
            }
        }
    }
    if (!useSkeletonHooks) {
        const uint16_t movaMask = static_cast<uint16_t>(
            reads.MovaAttrMask & ~(uint16_t{1U} << std::min<uint8_t>(posLoc, 15U)));
        for (const auto& attr : plan.VertexAttributes) {
            if (attr.Location >= 16U || ((movaMask & (uint16_t{1U} << attr.Location)) == 0U)) {
                continue;
            }
            if (idxAttr == nullptr ||
                attr.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
                attr.Format == Sm3dlPicaVertexFormat::SignedByte) {
                idxAttr = &attr;
                if (attr.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
                    attr.Format == Sm3dlPicaVertexFormat::SignedByte) {
                    break;
                }
            }
        }
    }

    const auto* idxBinding =
        idxAttr != nullptr ? FindVertexBinding(plan, idxAttr->Binding) : nullptr;
    const auto* weightBinding =
        weightAttr != nullptr ? FindVertexBinding(plan, weightAttr->Binding) : nullptr;

    const auto computeRawAnchor = [&]() noexcept -> std::optional<std::array<float, 3>> {
        VisualAttributeReader posReader;
        if (!posReader.Bind(plan, *posAttr) || posReader.Records == 0U) {
            return std::nullopt;
        }
        VisualAttributeReader idxReader;
        const bool hasIdx =
            idxAttr != nullptr && idxReader.Bind(plan, *idxAttr) && idxReader.Records > 0U;
        VisualAttributeReader weightReader;
        const bool hasWeight =
            useSkeletonHooks && weightAttr != nullptr &&
            weightReader.Bind(plan, *weightAttr) && weightReader.Records > 0U;

        const size_t indexSize = plan.IndicesAre16Bit ? 2U : 1U;
        const uint8_t* indexBytes = nullptr;
        if (plan.Indexed) {
            const auto indices = plan.ResolvedIndexBytes();
            if (indices.size() < size_t(plan.VertexCount) * indexSize) {
                return std::nullopt;
            }
            indexBytes = indices.data();
        }
        const auto resolveVertex = [&](size_t i, size_t& outVertex) noexcept -> bool {
            if (!plan.Indexed) {
                outVertex = i;
                return true;
            }
            int64_t v = indexBytes[i * indexSize];
            if (indexSize == 2U) {
                v |= int64_t(indexBytes[i * indexSize + 1U]) << 8;
            }
            v += plan.BaseVertex;
            if (v < 0) return false;
            outVertex = static_cast<size_t>(v);
            return true;
        };

        float nonHookTargetRaw = 0.0F;
        if (hasIdx && !useSkeletonHooks && targetSlot > 0U) {
            bool sawNonMultipleOf3 = false;
            bool sawPositive = false;
            const size_t probeLimit = std::min<size_t>(plan.VertexCount, 64U);
            for (size_t i = 0U; i < probeLimit; ++i) {
                size_t v = 0U;
                float b0 = 0.0F;
                if (!resolveVertex(i, v) || !idxReader.Read(v, 0U, b0) || !PlainFloat(b0)) {
                    continue;
                }
                if (b0 > 0.5F) {
                    sawPositive = true;
                    const int bi = static_cast<int>(std::lround(b0));
                    if ((bi % 3) != 0) {
                        sawNonMultipleOf3 = true;
                        break;
                    }
                }
            }
            nonHookTargetRaw = (sawPositive && !sawNonMultipleOf3)
                                   ? static_cast<float>(targetSlot * 3U)
                                   : static_cast<float>(targetSlot);
        }

        double slotSum[3] = {0.0, 0.0, 0.0};
        double slotWeight = 0.0;
        double allSum[3] = {0.0, 0.0, 0.0};
        size_t allCount = 0U;
        const float targetRowOffset = static_cast<float>(targetSlot * 3U);
        const size_t vertexStep = std::max<size_t>(1U, static_cast<size_t>(plan.VertexCount) / 64U);

        for (size_t i = 0U; i < plan.VertexCount; i += vertexStep) {
            size_t v = 0U;
            if (!resolveVertex(i, v)) continue;
            float px = 0.0F, py = 0.0F, pz = 0.0F;
            if (!posReader.Read(v, 0U, px) || !posReader.Read(v, 1U, py) ||
                !posReader.Read(v, 2U, pz) ||
                !PlainFloat(px) || !PlainFloat(py) || !PlainFloat(pz)) {
                continue;
            }
            allSum[0] += px;
            allSum[1] += py;
            allSum[2] += pz;
            ++allCount;

            if (hasIdx) {
                if (useSkeletonHooks) {
                    double wSlot = 0.0;
                    for (uint8_t bits = activeInfluenceMask; bits != 0U; bits &= bits - 1U) {
                        const size_t c = static_cast<size_t>(std::countr_zero(bits));
                        if (c >= idxAttr->ComponentCount) break;
                        float rawIdx = 0.0F;
                        if (!idxReader.Read(v, c, rawIdx) || !PlainFloat(rawIdx)) continue;
                        const float rowOff = rawIdx * boneIndexScale;
                        if (std::fabs(rowOff - targetRowOffset) > 0.25F) continue;
                        float w = 1.0F;
                        if (hasWeight && c < weightAttr->ComponentCount) {
                            if (!weightReader.Read(v, c, w) || !PlainFloat(w) || !(w > 0.0F)) {
                                continue;
                            }
                        }
                        wSlot += static_cast<double>(w);
                    }
                    if (wSlot > 0.0) {
                        slotSum[0] += static_cast<double>(px) * wSlot;
                        slotSum[1] += static_cast<double>(py) * wSlot;
                        slotSum[2] += static_cast<double>(pz) * wSlot;
                        slotWeight += wSlot;
                    }
                } else {
                    float b0 = 0.0F;
                    if (idxReader.Read(v, 0U, b0) && PlainFloat(b0) &&
                        std::fabs(b0 - nonHookTargetRaw) <= 0.25F) {
                        slotSum[0] += px;
                        slotSum[1] += py;
                        slotSum[2] += pz;
                        slotWeight += 1.0;
                    }
                }
            }
        }

        std::array<float, 3> raw{};
        if (slotWeight > 0.0) {
            raw = {static_cast<float>(slotSum[0] / slotWeight),
                   static_cast<float>(slotSum[1] / slotWeight),
                   static_cast<float>(slotSum[2] / slotWeight)};
        } else if (allCount > 0U) {
            const double inv = 1.0 / static_cast<double>(allCount);
            raw = {static_cast<float>(allSum[0] * inv),
                   static_cast<float>(allSum[1] * inv),
                   static_cast<float>(allSum[2] * inv)};
        } else {
            return std::nullopt;
        }
        if (!PlainFloat(raw[0]) || !PlainFloat(raw[1]) || !PlainFloat(raw[2])) {
            return std::nullopt;
        }
        return raw;
    };

    const bool canMemo =
        posBinding->SharedBytes != nullptr &&
        (idxBinding == nullptr || idxBinding->SharedBytes != nullptr) &&
        (weightBinding == nullptr || weightBinding->SharedBytes != nullptr) &&
        (!plan.Indexed || plan.SharedIndexBytes != nullptr);

    std::optional<std::array<float, 3>> raw;
    if (!canMemo) {
        raw = computeRawAnchor();
    } else {
        struct AnchorMemoEntry {
            std::shared_ptr<const std::vector<uint8_t>> PosBytes;
            std::shared_ptr<const std::vector<uint8_t>> IdxBytes;
            std::shared_ptr<const std::vector<uint8_t>> WeightBytes;
            std::shared_ptr<const std::vector<uint8_t>> IndexBytes;
            std::array<uint64_t, 12> Key{};
            std::array<float, 3> RawAnchor{};
            bool HasAnchor = false;
            bool Valid = false;
        };
        const auto packAttr = [](const Sm3dlPicaVulkanVertexBinding* b,
                                 const Sm3dlPicaVulkanVertexAttribute* a) noexcept -> uint64_t {
            if (b == nullptr || a == nullptr) return 0ULL;
            return (uint64_t{b->ByteStride} << 32U) |
                   (uint64_t{a->ByteOffset} << 16U) |
                   (uint64_t{a->ComponentCount} << 8U) |
                   (uint64_t{static_cast<uint8_t>(a->Format)} << 1U) |
                   uint64_t{b->InputRate == Sm3dlPicaVertexInputRate::PerInstance ? 1U : 0U};
        };
        const uint32_t idxScaleBits = useSkeletonHooks ? std::bit_cast<uint32_t>(boneIndexScale) : 0U;
        const std::array<uint64_t, 12> key{
            (uint64_t{posBinding->SharedByteOffset} << 32U) | uint64_t{posBinding->SharedByteSize},
            idxBinding != nullptr
                ? ((uint64_t{idxBinding->SharedByteOffset} << 32U) | uint64_t{idxBinding->SharedByteSize})
                : 0ULL,
            weightBinding != nullptr
                ? ((uint64_t{weightBinding->SharedByteOffset} << 32U) | uint64_t{weightBinding->SharedByteSize})
                : 0ULL,
            packAttr(posBinding, posAttr),
            packAttr(idxBinding, idxAttr),
            packAttr(weightBinding, weightAttr),
            (uint64_t{plan.VertexCount} << 32U) | uint64_t{static_cast<uint32_t>(plan.BaseVertex)},
            (uint64_t{plan.Indexed ? 1U : 0U} << 63U) |
                (uint64_t{plan.IndicesAre16Bit ? 1U : 0U} << 62U) |
                (uint64_t{useSkeletonHooks ? 1U : 0U} << 61U) |
                (uint64_t{activeInfluenceMask} << 52U) |
                (uint64_t{idxScaleBits} << 16U) |
                uint64_t{targetSlot & 0xFFFFU},
            posBinding->SharedBackingVersion,
            idxBinding != nullptr ? idxBinding->SharedBackingVersion : 0ULL,
            weightBinding != nullptr ? weightBinding->SharedBackingVersion : 0ULL,
            (uint64_t{posBinding->ContentVersionAvailable ? posBinding->ContentVersion : 0U} << 32U) |
                uint64_t{plan.IndexContentVersionAvailable ? plan.IndexContentVersion : 0U},
        };
        const auto* posPtr = posBinding->SharedBytes.get();
        const auto* idxPtr = idxBinding != nullptr ? idxBinding->SharedBytes.get() : nullptr;
        const auto* wPtr = weightBinding != nullptr ? weightBinding->SharedBytes.get() : nullptr;
        const auto* ibPtr = plan.Indexed ? plan.SharedIndexBytes.get() : nullptr;
        uint64_t hash = 14695981039346656037ULL;
        const auto mix = [&](uint64_t v) noexcept {
            hash ^= v;
            hash *= 1099511628211ULL;
        };
        mix(reinterpret_cast<uintptr_t>(posPtr));
        mix(reinterpret_cast<uintptr_t>(idxPtr));
        mix(reinterpret_cast<uintptr_t>(wPtr));
        mix(reinterpret_cast<uintptr_t>(ibPtr));
        for (uint64_t k : key) mix(k);

        constexpr size_t kCacheSize = 512U;
        thread_local std::array<AnchorMemoEntry, kCacheSize> cache{};
        auto& entry = cache[(hash ^ (hash >> 32U)) & (kCacheSize - 1U)];
        if (entry.Valid && entry.PosBytes.get() == posPtr &&
            entry.IdxBytes.get() == idxPtr && entry.WeightBytes.get() == wPtr &&
            entry.IndexBytes.get() == ibPtr && entry.Key == key) {
            if (!entry.HasAnchor) return storePlanCache(std::nullopt);
            raw = entry.RawAnchor;
        } else {
            raw = computeRawAnchor();
            entry.PosBytes = posBinding->SharedBytes;
            entry.IdxBytes = idxBinding != nullptr ? idxBinding->SharedBytes : nullptr;
            entry.WeightBytes = weightBinding != nullptr ? weightBinding->SharedBytes : nullptr;
            entry.IndexBytes = plan.Indexed ? plan.SharedIndexBytes : nullptr;
            entry.Key = key;
            entry.HasAnchor = raw.has_value();
            entry.RawAnchor = raw.value_or(std::array<float, 3>{});
            entry.Valid = true;
        }
    }
    if (!raw.has_value()) return storePlanCache(std::nullopt);
    if (posScale != 1.0F) {
        std::array<float, 3> scaled{(*raw)[0] * posScale, (*raw)[1] * posScale, (*raw)[2] * posScale};
        if (!PlainFloat(scaled[0]) || !PlainFloat(scaled[1]) || !PlainFloat(scaled[2])) {
            return storePlanCache(std::nullopt);
        }
        return storePlanCache(scaled);
    }
    return storePlanCache(raw);
}

size_t gLastJumpRow = 0;   // diagnostics (SM3DL_INTERP_JUMP_LOG)
float gLastJumpCost = 0.0F;
// How far a paired draw's place moved between the two steps: the cost
// (PlaceCost) and the move in world space of the matrix that moved most.
struct PlaceMove {
    bool Known = false;
    float Cost = 0.0F;
    float TranslationDistance = 0.0F;
    float ScaleCost = 0.0F;
    std::array<float, 3> Delta{};
};
PlaceMove MeasurePairMove(const Sm3dlPicaVulkanDrawPlan& before, const Sm3dlPicaVulkanDrawPlan& after,
                          const std::optional<PlaceView>& previousView, const std::optional<PlaceView>& currentView,
                          const std::array<uint64_t, 2>* precomputedChangedMask = nullptr) {
    PlaceMove move;
    if (!previousView || !currentView) return move;
    const auto& program = after.VertexShader.TemporalProgram;
    if (!program || !program->UsesWorldProjectionRows) return move;
    const auto& a = before.VertexShader.Uniforms.Floats;
    const auto& b = after.VertexShader.Uniforms.Floats;
    constexpr size_t kRows = 0x56U;
    if (a.size() < 0x5DU || b.size() != a.size()) return move;
    // Three rows whose 3x3 part is a turn with a scale: rows or columns at
    // right angles, of sizes within a factor of four (relaxed for extruded
    // stencil shadow volumes whose vertical axis is scaled up to ~1000x).
    // Lighting and colour rows that changed are not taken for a place.
    const bool isStencil = StencilDraw(after);
    const float maxAxisRatioSq = isStencil ? 1.0e6F : 16.0F;
    const auto transform = [maxAxisRatioSq](const auto& m, size_t row) {
        float v[3][3];
        for (size_t r = 0; r < 3U; ++r)
            for (size_t c = 0; c < 3U; ++c) {
                if (!PlainFloat(m[row + r][c])) return false;
                v[r][c] = m[row + r][c];
            }
        const float det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) -
                          v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) +
                          v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
        if (!PlainFloat(det) || std::fabs(det) <= 1.0e-9F) return false;
        const auto square = [&](bool columns) {
            float norm[3];
            for (size_t i = 0; i < 3U; ++i) {
                norm[i] = 0.0F;
                for (size_t k = 0; k < 3U; ++k) norm[i] += (columns ? v[k][i] : v[i][k]) * (columns ? v[k][i] : v[i][k]);
            }
            const float least = std::min({norm[0], norm[1], norm[2]});
            const float most = std::max({norm[0], norm[1], norm[2]});
            if (!(least > 1.0e-8F) || most > maxAxisRatioSq * least) return false;
            for (size_t i = 0; i < 3U; ++i)
                for (size_t j = i + 1U; j < 3U; ++j) {
                    float dot = 0.0F;
                    for (size_t k = 0; k < 3U; ++k) dot += columns ? v[k][i] * v[k][j] : v[i][k] * v[j][k];
                    if (dot * dot > 0.0625F * norm[i] * norm[j]) return false;
                }
            return true;
        };
        return square(false) || square(true);
    };
    // Only matrices the draw reads: the rows other draws left behind change
    // from step to step with those draws (the ground of World 5-4 carried a
    // mole's matrix in c28-c30).
    std::array<uint64_t, 2> changedMask{};
    if (precomputedChangedMask != nullptr) {
        constexpr uint64_t kHighRowsMask = (uint64_t{1} << (kRows - 64U)) - 1ULL;
        changedMask[0] = (*precomputedChangedMask)[0];
        changedMask[1] = (*precomputedChangedMask)[1] & kHighRowsMask;
    } else {
        const uint32_t activePages = ActiveVertexFloatPageMask(before, after);
        for (uint32_t pages = activePages & 0x001FFFFFU; pages != 0U; pages &= pages - 1U) {
            const size_t base = static_cast<size_t>(std::countr_zero(pages)) * 4U;
            const uint32_t diffMask = DiffFloatRows4Mask(&a[base], &b[base]);
            if (diffMask != 0U) {
                changedMask[base >> 6U] |= static_cast<uint64_t>(diffMask) << (base & 63U);
            }
        }
        if ((activePages & (uint32_t{1U} << 21U)) != 0U) {
            if (!SameFloatRowBits(a[0x54U], b[0x54U])) {
                changedMask[1] |= uint64_t{1} << (0x54U - 64U);
            }
            if (!SameFloatRowBits(a[0x55U], b[0x55U])) {
                changedMask[1] |= uint64_t{1} << (0x55U - 64U);
            }
        }
    }
    if ((changedMask[0] | changedMask[1]) == 0ULL) return move;
    const auto changed = [&](size_t row) noexcept {
        return ((changedMask[row >> 6U] >> (row & 63U)) & 1ULL) != 0ULL;
    };
    const DrawUniformReads afterReads = UniformReadsByDraw(after);
    if ((afterReads.Direct[0] | afterReads.Direct[1] |
         afterReads.Indexed[0] | afterReads.Indexed[1]) == 0ULL) {
        return move;
    }
    size_t minIndexedRow = kRows;
    if (afterReads.Indexed[0] != 0ULL) {
        minIndexedRow = static_cast<size_t>(std::countr_zero(afterReads.Indexed[0]));
    } else if (afterReads.Indexed[1] != 0ULL) {
        minIndexedRow = 64U + static_cast<size_t>(std::countr_zero(afterReads.Indexed[1]));
    }
    const auto reads = [&](size_t row) noexcept {
        const uint64_t bit = uint64_t{1} << (row & 63U);
        return ((afterReads.Direct[row >> 6U] & bit) != 0ULL) || row >= minIndexedRow;
    };
    struct SlotMeasure {
        bool Valid = false;
        size_t Start = 0U;
        float Cost = std::numeric_limits<float>::max();
        float TransDist = 0.0F;
        float ScaleCost = 0.0F;
        float RotCost = 0.0F;
        float LinearNorm = 0.0F;
        std::array<float, 3> Delta{};
    };
    const auto measureSlot = [&](size_t start,
                                 const std::array<float, 3>* anchorA,
                                 const std::array<float, 3>* anchorB) noexcept -> SlotMeasure {
        SlotMeasure out;
        out.Start = start;
        if (!reads(start) || !reads(start + 1U) || !reads(start + 2U)) return out;
        if (!transform(a, start) || !transform(b, start)) return out;
        for (size_t reading = 0; reading < 2U; ++reading) {
            DrawPlace from;
            DrawPlace to;
            bool ok = reading == 0U
                          ? (MatrixPlaceWorld(&a[start], from) && MatrixPlaceWorld(&b[start], to))
                          : (MatrixPlace(&a[start], *previousView, from) &&
                             MatrixPlace(&b[start], *currentView, to));
            if (ok && anchorA != nullptr && anchorB != nullptr) {
                ok = ApplyDrawPlaceAnchor(from, *anchorA) && ApplyDrawPlaceAnchor(to, *anchorB);
            }
            if (ok) {
                float transDist = 0.0F;
                float scaleCost = 0.0F;
                float rotCost = 0.0F;
                const float value = PlaceCostParts(from, to, &transDist, &scaleCost, &rotCost);
                if (value < out.Cost) {
                    out.Valid = true;
                    out.Cost = value;
                    out.TransDist = transDist;
                    out.ScaleCost = scaleCost;
                    out.RotCost = rotCost;
                    out.LinearNorm = 0.5F * (from.LinearNorm + to.LinearNorm);
                    for (size_t k = 0; k < 3U; ++k) out.Delta[k] = to.Translation[k] - from.Translation[k];
                }
            }
        }
        return out;
    };
    const auto adoptSlot = [&](const SlotMeasure& slot) noexcept -> bool {
        if (!slot.Valid) return false;
        if (!move.Known || slot.Cost > move.Cost) {
            move.Known = true;
            move.Cost = slot.Cost;
            move.TranslationDistance = slot.TransDist;
            move.ScaleCost = slot.ScaleCost;
            move.Delta = slot.Delta;
            gLastJumpRow = slot.Start;
            gLastJumpCost = slot.Cost;
        }
        return true;
    };
    const auto measureStart = [&](size_t start) noexcept -> bool {
        return adoptSlot(measureSlot(start, nullptr, nullptr));
    };
    // For NW4C indexed bone-palette shaders (minIndexedRow == 25), bone 0
    // (c25..c27) is M_skin = M_world * M_invBind while trailing slots
    // (c28..c85) frequently retain stale matrices from previously drawn
    // skinned actors. When bone 0 is a distal bone with a large inverse-bind
    // offset (e.g. Utsubo JawUnder1 |ibm_t| = 839u), raw M_skin[:,3] swings by
    // 170-274u/step on a 12-degree rotation. Transform the cached model-space
    // vertex anchor through M_skin[25] to cancel -R_world * R_invBind * t_bind
    // while keeping real world motion and teleports intact.
    const bool hasNw4cPaletteRoot =
        gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) &&
        minIndexedRow == 25U &&
        reads(25U) && reads(26U) && reads(27U) &&
        transform(a, 25U) && transform(b, 25U);
    const size_t scanLimit = hasNw4cPaletteRoot ? 25U : kRows;
    for (size_t row = 0; row < scanLimit;) {
        if (!changed(row)) {
            ++row;
            continue;
        }
        size_t end = row;
        while (end < scanLimit && changed(end)) ++end;
        // Every matrix of the run (three rows each from its first row), or,
        // for a run of one or two rows, the three rows around it.
        const size_t first = end - row >= 3U ? row : (row >= 3U - (end - row) ? row - (3U - (end - row)) : 0U);
        for (size_t start = first; start + 3U <= scanLimit && start < end; start += end - row >= 3U ? 3U : 1U) {
            if (end - row < 3U && start > row) break;
            if (!measureStart(start)) continue;
            // The first matrix of a bone palette (c25+) is the model's own;
            // the ones behind it move with it. Before c25, keep checking so
            // c3..c5 is still measured when c0..c5 forms one contiguous run.
            if (end - row >= 3U && start >= 25U) break;
        }
        row = end;
    }
    if (hasNw4cPaletteRoot) {
        const DrawUniformReads beforeReads = UniformReadsByDraw(before);
        const auto anchorA = Nw4cSkinnedVertexAnchor(before, 25U, beforeReads);
        const auto anchorB = Nw4cSkinnedVertexAnchor(after, 25U, afterReads);
        if (anchorA.has_value() && anchorB.has_value()) {
            adoptSlot(measureSlot(25U, &*anchorA, &*anchorB));
        } else {
            SlotMeasure chosen = measureSlot(25U, nullptr, nullptr);
            // Synthetic draws without vertex bytes: if bone 0 shows a large
            // translation paired with noticeable rotation (possible distal-bone
            // inverse-bind lever arm), check contiguous changed active palette
            // slots for a strictly less-rotating bone of compatible scale.
            constexpr float kMinDistalRotCost = 0.08F * kPlaceRotationWeight;
            if (chosen.Valid && chosen.TransDist > 50.0F &&
                chosen.RotCost >= kMinDistalRotCost && chosen.ScaleCost <= 25.0F) {
                SlotMeasure bestAlt;
                for (size_t start = 28U; start + 3U <= kRows; start += 3U) {
                    if (!reads(start) || !reads(start + 1U) || !reads(start + 2U) ||
                        !transform(a, start) || !transform(b, start)) {
                        break;
                    }
                    if (!changed(start) && !changed(start + 1U) && !changed(start + 2U)) {
                        continue;
                    }
                    const SlotMeasure alt = measureSlot(start, nullptr, nullptr);
                    if (!alt.Valid || alt.ScaleCost > 25.0F) continue;
                    if (alt.LinearNorm < 0.25F * chosen.LinearNorm ||
                        alt.LinearNorm > 4.0F * chosen.LinearNorm) {
                        continue;
                    }
                    if (alt.RotCost < 0.5F * chosen.RotCost && alt.Cost < chosen.Cost) {
                        if (!bestAlt.Valid || alt.RotCost < bestAlt.RotCost - 1.0e-3F ||
                            (std::fabs(alt.RotCost - bestAlt.RotCost) <= 1.0e-3F && alt.Cost < bestAlt.Cost)) {
                            bestAlt = alt;
                        }
                    }
                }
                if (bestAlt.Valid) {
                    chosen = bestAlt;
                }
            }
            adoptSlot(chosen);
        }
    }
    return move;
}

// The largest change of a last column (a matrix row's translation) between
// the two steps. Under kPlaceQuietMove no matrix of the pair can have a cost
// over kPlaceMaxThreshold (the three translations give at most 87 units of
// distance under the world reading, a turn at most 100): the pair is not
// measured. Most pairs of a step are quiet; this keeps the jump rule's cost
// to one subtraction per row for them.
constexpr float kPlaceQuietMove = 50.0F;

// The moves of the last analysed transition, by draw index of its newer
// frame: a draw jumps when it moved over kPlaceMaxThreshold AND its move
// differs by more than that from its move in the step before. Mario falls
// about 200 units a step in the sky levels (Special 2-1): the same move step
// after step is motion, not a jump. Without the step before (the first
// transition, another thread's) nothing is called a jump.
struct PlaceMoveHistory {
    uint64_t Sequence = ~0ULL;
    std::vector<std::array<float, 3>> Delta;
    // 0 = unknown, 1 = confirmed velocity from a paired draw,
    // 2 = tentative cold-start delta awaiting next-step confirmation.
    std::vector<uint8_t> Known;
    bool HasEntries = false;
};
struct PlaceMoveHistoryState {
    PlaceMoveHistory History;
    PlaceMoveHistory Building;
    bool BuildingPrepared = false;
};
thread_local PlaceMoveHistoryState gPlaceMoveState;

// Counters for SM3DL_INTERP_STENCIL_DUMP (desktop).
struct PlacePairingStats {
    uint64_t Groups = 0;
    uint64_t OrderKept = 0;
    uint64_t Pairs = 0;
    uint64_t Reordered = 0;
    uint64_t Unpaired = 0;
    uint64_t Jumps = 0;
    uint64_t Nanoseconds = 0;
};
PlacePairingStats gPlacePairingStats;
bool PlacePairingTimed() {
#if defined(__SWITCH__)
    return false;
#else
    static const bool timed = std::getenv("SM3DL_INTERP_STENCIL_DUMP") != nullptr;
    return timed;
#endif
}

// Kept between calls: the matcher runs for every pair of game steps and a
// step has tens of groups.
struct PlacePairingScratch {
    struct Candidate {
        float Cost;
        uint32_t Current;
        uint32_t Previous;
    };
    std::array<std::vector<DrawPlace>, 2> Previous;  // by reading: world rows, view rows
    std::array<std::vector<DrawPlace>, 2> Current;
    std::array<std::vector<float>, 2> Cost;
    std::vector<float> Closest;
    std::vector<Candidate> Candidates;
    std::vector<uint8_t> CurrentTaken;
    std::vector<uint8_t> PreviousTaken;
    std::vector<uint32_t> BestPrev;
    std::vector<uint32_t> CycleStamp;
};

// Frame camera view rows and their place-pairing inverses, computed at most
// once per transition across lead damping, place pairing groups, and analysis.
struct VisualPreparedViews {
    bool RowsResolved = false;
    std::optional<VisualViewRows> PreviousRows;
    std::optional<VisualViewRows> CurrentRows;
    bool PlaceResolved = false;
    std::optional<PlaceView> PreviousPlace;
    std::optional<PlaceView> CurrentPlace;

    void ResolveRows(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current) {
        if (RowsResolved) return;
        PreviousRows = FrameViewRows(previous);
        CurrentRows = FrameViewRows(current);
        RowsResolved = true;
    }

    bool ResolvePlace(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current) {
        if (!PlaceResolved) {
            ResolveRows(previous, current);
            if (PreviousRows && CurrentRows) {
                PreviousPlace = InvertPlaceView(*PreviousRows);
                CurrentPlace = InvertPlaceView(*CurrentRows);
            }
            PlaceResolved = true;
        }
        return PreviousPlace.has_value() && CurrentPlace.has_value();
    }
};

struct NonNw4cWorldPlace {
    std::array<float, 3> WorldPos{};
    std::array<float, 2> NdcPos{};
    float ClipW = 0.0F;
    float Det = 0.0F;
    std::array<std::array<float, 3>, 3> Basis{};
    std::array<float, 3> AxisNorm{};
    bool Valid = false;
};

bool ExtractNonNw4cWorldPlace(const std::array<std::array<float, 4>, 96>& floats,
                              const std::array<std::array<float, 4>, 96>& cameraFloats,
                              size_t projRow, size_t viewRow, size_t matRow,
                              NonNw4cWorldPlace& out) noexcept {
    out = {};
    if (projRow + 4U > 96U || viewRow + 3U > 96U || matRow + 3U > 96U) {
        return false;
    }
    for (size_t r = 0U; r < 3U; ++r) {
        if (!PlainFloat(floats[matRow + r][3])) {
            return false;
        }
        out.WorldPos[r] = floats[matRow + r][3];
        float normSq = 0.0F;
        for (size_t c = 0U; c < 3U; ++c) {
            const float v = floats[matRow + r][c];
            if (!PlainFloat(v)) {
                return false;
            }
            out.Basis[r][c] = v;
            normSq += v * v;
        }
        const float n = std::sqrt(normSq);
        if (!PlainFloat(n) || n <= 1.0e-6F) {
            return false;
        }
        out.AxisNorm[r] = n;
    }
    const auto& b = out.Basis;
    const float det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) -
                      b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) +
                      b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    if (!PlainFloat(det) || std::fabs(det) <= 1.0e-8F) {
        return false;
    }
    out.Det = det;
    float viewPt[4] = {0.0F, 0.0F, 0.0F, 1.0F};
    for (size_t r = 0U; r < 3U; ++r) {
        const auto& vr = cameraFloats[viewRow + r];
        viewPt[r] = vr[0] * out.WorldPos[0] + vr[1] * out.WorldPos[1] +
                    vr[2] * out.WorldPos[2] + vr[3];
        if (!PlainFloat(viewPt[r])) {
            return false;
        }
    }
    const auto dot4 = [&](size_t row) noexcept {
        const auto& pr = cameraFloats[row];
        return pr[0] * viewPt[0] + pr[1] * viewPt[1] + pr[2] * viewPt[2] + pr[3];
    };
    const float clipX = dot4(projRow + 0U);
    const float clipY = dot4(projRow + 1U);
    const float clipW = dot4(projRow + 3U);
    if (!PlainFloat(clipX) || !PlainFloat(clipY) || !PlainFloat(clipW)) {
        return false;
    }
    out.ClipW = clipW;
    if (std::fabs(clipW) > 1.0e-4F) {
        const float invW = 1.0F / clipW;
        out.NdcPos = {clipX * invW, clipY * invW};
    }
    out.Valid = true;
    return true;
}

bool NonNw4cPlacesCompatible(const NonNw4cWorldPlace& a, const NonNw4cWorldPlace& b,
                             float& outNdcDist, bool& outBadBasisOrScale) noexcept {
    outNdcDist = 100.0F;
    outBadBasisOrScale = false;
    if (!a.Valid || !b.Valid) {
        return false;
    }
    if ((a.Det > 0.0F) != (b.Det > 0.0F)) {
        outBadBasisOrScale = true;
    } else {
        for (size_t r = 0U; r < 3U; ++r) {
            const float ratio = a.AxisNorm[r] / b.AxisNorm[r];
            if (ratio > 2.0F || ratio < 0.5F) {
                outBadBasisOrScale = true;
                break;
            }
            const float dot = a.Basis[r][0] * b.Basis[r][0] +
                              a.Basis[r][1] * b.Basis[r][1] +
                              a.Basis[r][2] * b.Basis[r][2];
            if (dot < 0.0F) {
                outBadBasisOrScale = true;
                break;
            }
        }
    }
    const bool aFront = a.ClipW > 1.0e-4F;
    const bool bFront = b.ClipW > 1.0e-4F;
    if (aFront != bFront || (!aFront && !bFront && std::fabs(a.ClipW) <= 1.0e-4F)) {
        outNdcDist = 10.0F;
        return true;
    }
    outNdcDist = std::hypot(b.NdcPos[0] - a.NdcPos[0], b.NdcPos[1] - a.NdcPos[1]);
    return PlainFloat(outNdcDist);
}

bool NonNw4cDrawTransformJumps(const Sm3dlPicaVulkanDrawPlan& previousDraw,
                               const Sm3dlPicaVulkanDrawPlan& currentDraw,
                               bool prevDeltaKnown, const std::array<float, 3>& prevDelta,
                               std::array<float, 3>& outWorldDelta, bool& outDeltaValid) noexcept {
    outWorldDelta = {};
    outDeltaValid = false;
    const auto& curProgram = currentDraw.VertexShader.TemporalProgram;
    const auto& prevProgram = previousDraw.VertexShader.TemporalProgram;
    if (!curProgram || !prevProgram ||
        currentDraw.VertexShader.StateKey != previousDraw.VertexShader.StateKey ||
        NonNw4cFlatOrthoDraw(currentDraw)) {
        return false;
    }
    const Dp4CameraUniformRows dp4Rows = FindDp4CameraUniformRows(*curProgram);
    if (!dp4Rows.HasProjection || !dp4Rows.HasView || !dp4Rows.HasModel) {
        return false;
    }
    const auto& prevFloats = previousDraw.VertexShader.Uniforms.Floats;
    const auto& curFloats = currentDraw.VertexShader.Uniforms.Floats;
    if (!HasPerspectiveProjectionAt(curFloats, dp4Rows.ProjectionFirstRow)) {
        return false;
    }
    const size_t matRow = dp4Rows.ModelFirstRow;
    if (matRow + 3U > 96U) {
        return false;
    }
    const bool modelChanged =
        !SameFloatRowBits(prevFloats[matRow + 0U], curFloats[matRow + 0U]) ||
        !SameFloatRowBits(prevFloats[matRow + 1U], curFloats[matRow + 1U]) ||
        !SameFloatRowBits(prevFloats[matRow + 2U], curFloats[matRow + 2U]);
    if (modelChanged) {
        NonNw4cWorldPlace placePrev{};
        NonNw4cWorldPlace placeCur{};
        if (ExtractNonNw4cWorldPlace(prevFloats, curFloats, dp4Rows.ProjectionFirstRow,
                                     dp4Rows.ViewFirstRow, matRow, placePrev) &&
            ExtractNonNw4cWorldPlace(curFloats, curFloats, dp4Rows.ProjectionFirstRow,
                                     dp4Rows.ViewFirstRow, matRow, placeCur)) {
            outWorldDelta = {
                placeCur.WorldPos[0] - placePrev.WorldPos[0],
                placeCur.WorldPos[1] - placePrev.WorldPos[1],
                placeCur.WorldPos[2] - placePrev.WorldPos[2],
            };
            outDeltaValid = true;
            float ndcDist = 0.0F;
            bool badBasisOrScale = false;
            if (NonNw4cPlacesCompatible(placePrev, placeCur, ndcDist, badBasisOrScale)) {
                if (badBasisOrScale) {
                    return true;
                }
                constexpr float kNonNw4cMaxStepNdc = 0.35F;
                if (ndcDist > kNonNw4cMaxStepNdc) {
                    bool collinear = false;
                    if (prevDeltaKnown) {
                        const float dSq = outWorldDelta[0] * outWorldDelta[0] +
                                          outWorldDelta[1] * outWorldDelta[1] +
                                          outWorldDelta[2] * outWorldDelta[2];
                        const float errX = outWorldDelta[0] - prevDelta[0];
                        const float errY = outWorldDelta[1] - prevDelta[1];
                        const float errZ = outWorldDelta[2] - prevDelta[2];
                        const float errSq = errX * errX + errY * errY + errZ * errZ;
                        collinear = dSq > 1.0e-6F && errSq <= 0.25F * dSq;
                    }
                    if (!collinear) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool PairNonNw4cGroupByWorldMatrix(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                   std::span<const VisualKeyedDraw> previousIndices,
                                   std::span<const VisualKeyedDraw> currentIndices,
                                   std::vector<std::optional<VisualDrawMatch>>& previousByCurrent,
                                   uint8_t* previousMatched, uint8_t* currentMatched, VisualDrawMatchKind kind,
                                   size_t& matches) {
    const size_t currentCount = currentIndices.size();
    const size_t previousCount = previousIndices.size();
    const auto* const previousDraws = previous.Draws.data();
    const auto* const currentDraws = current.Draws.data();
    const auto& lead = currentDraws[currentIndices[0].second];
    if (!lead.VertexShader.TemporalProgram || NonNw4cFlatOrthoDraw(lead)) {
        return false;
    }
    const Dp4CameraUniformRows dp4Rows = FindDp4CameraUniformRows(*lead.VertexShader.TemporalProgram);
    if (!dp4Rows.HasProjection || !dp4Rows.HasView || !dp4Rows.HasModel) {
        return false;
    }
    const auto& camFloats = lead.VertexShader.Uniforms.Floats;
    if (!HasPerspectiveProjectionAt(camFloats, dp4Rows.ProjectionFirstRow)) {
        return false;
    }
    const size_t matRow = dp4Rows.ModelFirstRow;
    if (matRow + 3U > 96U) {
        return false;
    }
    // Verify the model matrix actually varies across the multi-draw frame.
    const bool useCurrentSide = currentCount >= 2U;
    const Sm3dlPicaVulkanDrawPlan* const diffDraws = useCurrentSide ? currentDraws : previousDraws;
    const std::span<const VisualKeyedDraw> diffIndices = useCurrentSide ? currentIndices : previousIndices;
    const auto& refFloats = diffDraws[diffIndices[0].second].VertexShader.Uniforms.Floats;
    bool differs = false;
    for (size_t n = 1U; n < diffIndices.size() && !differs; ++n) {
        const auto& f = diffDraws[diffIndices[n].second].VertexShader.Uniforms.Floats;
        if (!SameFloatRowBits(refFloats[matRow + 0U], f[matRow + 0U]) ||
            !SameFloatRowBits(refFloats[matRow + 1U], f[matRow + 1U]) ||
            !SameFloatRowBits(refFloats[matRow + 2U], f[matRow + 2U])) {
            differs = true;
        }
    }
    if (!differs) {
        return false;
    }
    std::vector<NonNw4cWorldPlace> prevPlaces(previousCount);
    std::vector<NonNw4cWorldPlace> curPlaces(currentCount);
    for (size_t p = 0U; p < previousCount; ++p) {
        if (!ExtractNonNw4cWorldPlace(previousDraws[previousIndices[p].second].VertexShader.Uniforms.Floats,
                                      camFloats, dp4Rows.ProjectionFirstRow, dp4Rows.ViewFirstRow,
                                      matRow, prevPlaces[p])) {
            return false;
        }
    }
    for (size_t c = 0U; c < currentCount; ++c) {
        if (!ExtractNonNw4cWorldPlace(currentDraws[currentIndices[c].second].VertexShader.Uniforms.Floats,
                                      camFloats, dp4Rows.ProjectionFirstRow, dp4Rows.ViewFirstRow,
                                      matRow, curPlaces[c])) {
            return false;
        }
    }
    constexpr float kMaxPairNdc = 0.35F;
    if (currentCount == previousCount) {
        bool orderQuiet = true;
        for (size_t n = 0U; n < currentCount; ++n) {
            float ndcDist = 0.0F;
            bool badBasis = false;
            if (!NonNw4cPlacesCompatible(prevPlaces[n], curPlaces[n], ndcDist, badBasis) ||
                badBasis || ndcDist > 0.05F) {
                orderQuiet = false;
                break;
            }
        }
        if (orderQuiet) {
            return false;
        }
    }
    struct PairCand {
        size_t Cur = 0U;
        size_t Prev = 0U;
        float Cost = 0.0F;
    };
    std::vector<PairCand> cands;
    cands.reserve(currentCount * previousCount);
    for (size_t c = 0U; c < currentCount; ++c) {
        for (size_t p = 0U; p < previousCount; ++p) {
            float ndcDist = 0.0F;
            bool badBasis = false;
            if (!NonNw4cPlacesCompatible(prevPlaces[p], curPlaces[c], ndcDist, badBasis) ||
                badBasis || ndcDist > kMaxPairNdc) {
                continue;
            }
            const float dx = curPlaces[c].WorldPos[0] - prevPlaces[p].WorldPos[0];
            const float dy = curPlaces[c].WorldPos[1] - prevPlaces[p].WorldPos[1];
            const float dz = curPlaces[c].WorldPos[2] - prevPlaces[p].WorldPos[2];
            const float tieWorld = std::sqrt(dx * dx + dy * dy + dz * dz) * 1.0e-5F;
            cands.push_back({c, p, ndcDist + tieWorld});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const PairCand& a, const PairCand& b) noexcept {
        if (a.Cost != b.Cost) return a.Cost < b.Cost;
        if (a.Cur != b.Cur) return a.Cur < b.Cur;
        return a.Prev < b.Prev;
    });
    std::vector<uint8_t> usedCur(currentCount, 0U);
    std::vector<uint8_t> usedPrev(previousCount, 0U);
    const bool equalCardinality = (currentCount == previousCount);
    for (const auto& cand : cands) {
        if (usedCur[cand.Cur] != 0U || usedPrev[cand.Prev] != 0U) {
            continue;
        }
        const size_t curIdx = currentIndices[cand.Cur].second;
        const size_t prevIdx = previousIndices[cand.Prev].second;
        if (currentMatched[curIdx] != 0U || previousMatched[prevIdx] != 0U) {
            continue;
        }
        if (!HaveMatchingStructuralLayout(previousDraws[prevIdx], currentDraws[curIdx])) {
            continue;
        }
        usedCur[cand.Cur] = 1U;
        usedPrev[cand.Prev] = 1U;
        currentMatched[curIdx] = 1U;
        previousMatched[prevIdx] = 1U;
        previousByCurrent[curIdx] = VisualDrawMatch{prevIdx, kind, equalCardinality};
        ++matches;
    }
    return true;
}

bool PairGroupByPlace(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                      std::span<const VisualKeyedDraw> previousIndices,
                      std::span<const VisualKeyedDraw> currentIndices,
                      std::vector<std::optional<VisualDrawMatch>>& previousByCurrent,
                      uint8_t* previousMatched, uint8_t* currentMatched, VisualDrawMatchKind kind,
                      size_t& matches, VisualPreparedViews* preparedViews = nullptr,
                      PlaceMoveHistoryState* moveState = nullptr) {
    const size_t currentCount = currentIndices.size();
    const size_t previousCount = previousIndices.size();
    // Groups of up to kPlacePairingMaxGroup draws (including 2 -> 1 and 1 -> 2
    // transitions when collecting the second-to-last coin): the cost matrix
    // grows with the square.
    if (currentCount == 0U || previousCount == 0U ||
        (currentCount < 2U && previousCount < 2U) ||
        currentCount > kPlacePairingMaxGroup || previousCount > kPlacePairingMaxGroup) {
        return false;
    }
    const auto* const previousDraws = previous.Draws.data();
    const auto* const currentDraws = current.Draws.data();
    const auto& lead = currentDraws[currentIndices[0].second];
    if (StencilDraw(lead)) {
        if (!StencilPlacePairingEnabled()) return false;
    } else if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) {
        if (!ModelPlacePairingEnabled()) return false;
        return PairNonNw4cGroupByWorldMatrix(previous, current, previousIndices, currentIndices,
                                             previousByCurrent, previousMatched, currentMatched,
                                             kind, matches);
    } else if (!ModelPlacePairingEnabled() ||
               !lead.VertexShader.TemporalProgram || !lead.VertexShader.TemporalProgram->UsesWorldProjectionRows) {
        return false;
    }
    struct Timer {
        std::chrono::steady_clock::time_point Start;
        bool On;
        Timer() : On(PlacePairingTimed()) {
            if (On) Start = std::chrono::steady_clock::now();
        }
        ~Timer() {
            if (On) {
                gPlacePairingStats.Nanoseconds += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start)
                        .count());
            }
        }
    } timer;
    const auto& first = lead.VertexShader.Uniforms.Floats;
    if (first.size() < 0x5DU) return false;
    for (const auto& keyed : currentIndices)
        if (currentDraws[keyed.second].VertexShader.Uniforms.Floats.size() != first.size()) return false;
    for (const auto& keyed : previousIndices)
        if (previousDraws[keyed.second].VertexShader.Uniforms.Floats.size() != first.size()) return false;
    // Always diff strictly within one multi-draw frame (never across frames)
    // so frame-global uniform drift (e.g. c0..c2) on a 2 -> 1 shrink never
    // masquerades as a per-instance spatial matrix.
    const bool useCurrentSide = currentCount >= 2U;
    const Sm3dlPicaVulkanDrawPlan* const diffDraws = useCurrentSide ? currentDraws : previousDraws;
    const std::span<const VisualKeyedDraw> diffIndices = useCurrentSide ? currentIndices : previousIndices;
    const auto& diffRefDraw = diffDraws[diffIndices[0].second];
    const auto& diffRefFloats = diffRefDraw.VertexShader.Uniforms.Floats;
    std::array<uint64_t, 2> differsMask{};
    const auto accumulateDiffs = [&](const Sm3dlPicaVulkanDrawPlan& drawN) noexcept {
        const auto& floats = drawN.VertexShader.Uniforms.Floats;
        const uint32_t activePages = ActiveVertexFloatPageMask(diffRefDraw, drawN);
        for (uint32_t pages = activePages & 0x001FFFFFU; pages != 0U; pages &= pages - 1U) {
            const size_t base = static_cast<size_t>(std::countr_zero(pages)) * 4U;
            const uint32_t diff = DiffFloatRows4Mask(&diffRefFloats[base], &floats[base]);
            if (diff != 0U) {
                differsMask[base >> 6U] |= static_cast<uint64_t>(diff) << (base & 63U);
            }
        }
        if ((activePages & (uint32_t{1U} << 21U)) != 0U) {
            if (!SameFloatRowBits(diffRefFloats[0x54U], floats[0x54U])) {
                differsMask[1] |= uint64_t{1} << (0x54U - 64U);
            }
            if (!SameFloatRowBits(diffRefFloats[0x55U], floats[0x55U])) {
                differsMask[1] |= uint64_t{1} << (0x55U - 64U);
            }
        }
    };
    for (size_t n = 1U; n < diffIndices.size(); ++n) {
        accumulateDiffs(diffDraws[diffIndices[n].second]);
    }
    if ((differsMask[0] | differsMask[1]) == 0ULL) return false;
    const auto rowDiffers = [&](size_t row) noexcept {
        return ((differsMask[row >> 6U] >> (row & 63U)) & 1ULL) != 0ULL;
    };
    const auto invertibleMatrix = [](const std::array<std::array<float, 4>, 96>& m, size_t row) noexcept {
        for (size_t r = row; r < row + 3U; ++r)
            for (size_t c = 0; c < 3U; ++c)
                if (!PlainFloat(m[r][c])) return false;
        const float det = m[row][0] * (m[row + 1][1] * m[row + 2][2] - m[row + 1][2] * m[row + 2][1]) -
                          m[row][1] * (m[row + 1][0] * m[row + 2][2] - m[row + 1][2] * m[row + 2][0]) +
                          m[row][2] * (m[row + 1][0] * m[row + 2][1] - m[row + 1][1] * m[row + 2][0]);
        return PlainFloat(det) && std::abs(det) > 1.0e-6F;
    };
    const auto invertible = [&](size_t row) noexcept {
        return invertibleMatrix(first, row) && (useCurrentSide || invertibleMatrix(diffRefFloats, row));
    };
    const DrawUniformReads leadReads = UniformReadsByDraw(lead);
    const bool haveReads =
        (leadReads.Direct[0] | leadReads.Direct[1] | leadReads.Indexed[0] | leadReads.Indexed[1]) != 0ULL;
    constexpr size_t kPlaceRows = 0x56U;
    size_t minIndexedRow = kPlaceRows;
    if (leadReads.Indexed[0] != 0ULL) {
        minIndexedRow = static_cast<size_t>(std::countr_zero(leadReads.Indexed[0]));
    } else if (leadReads.Indexed[1] != 0ULL) {
        minIndexedRow = 64U + static_cast<size_t>(std::countr_zero(leadReads.Indexed[1]));
    }
    const auto rowRead = [&](size_t row) noexcept {
        if (!haveReads) return true;
        const uint64_t bit = uint64_t{1} << (row & 63U);
        return ((leadReads.Direct[row >> 6U] & bit) != 0ULL) || row >= minIndexedRow;
    };
    const auto matrixRead = [&](size_t start) noexcept {
        return rowRead(start) && rowRead(start + 1U) && rowRead(start + 2U);
    };
    const auto translationSpread = [&](size_t start) noexcept -> float {
        const bool useSkinnedAnchor =
            minIndexedRow == 25U && start >= 25U && ((start - 25U) % 3U) == 0U;
        std::array<std::array<float, 3>, kPlacePairingMaxGroup> anchors{};
        bool allAnchored = useSkinnedAnchor;
        if (useSkinnedAnchor) {
            for (size_t n = 0U; n < diffIndices.size(); ++n) {
                const auto anchor = Nw4cSkinnedVertexAnchor(diffDraws[diffIndices[n].second], start, leadReads);
                if (!anchor.has_value()) {
                    allAnchored = false;
                    break;
                }
                anchors[n] = *anchor;
            }
        }
        float minX = std::numeric_limits<float>::infinity();
        float maxX = -std::numeric_limits<float>::infinity();
        float minY = minX;
        float maxY = maxX;
        float minZ = minX;
        float maxZ = maxX;
        for (size_t n = 0U; n < diffIndices.size(); ++n) {
            const auto& m = diffDraws[diffIndices[n].second].VertexShader.Uniforms.Floats;
            float tx = m[start][3];
            float ty = m[start + 1U][3];
            float tz = m[start + 2U][3];
            if (allAnchored) {
                const auto& anc = anchors[n];
                tx += m[start][0] * anc[0] + m[start][1] * anc[1] + m[start][2] * anc[2];
                ty += m[start + 1U][0] * anc[0] + m[start + 1U][1] * anc[1] + m[start + 1U][2] * anc[2];
                tz += m[start + 2U][0] * anc[0] + m[start + 2U][1] * anc[1] + m[start + 2U][2] * anc[2];
            }
            if (!PlainFloat(tx) || !PlainFloat(ty) || !PlainFloat(tz)) return -1.0F;
            if (tx < minX) minX = tx;
            if (tx > maxX) maxX = tx;
            if (ty < minY) minY = ty;
            if (ty > maxY) maxY = ty;
            if (tz < minZ) minZ = tz;
            if (tz > maxZ) maxZ = tz;
        }
        const float dx = maxX - minX;
        const float dy = maxY - minY;
        const float dz = maxZ - minZ;
        const float spreadSq = dx * dx + dy * dy + dz * dz;
        if (!PlainFloat(spreadSq)) return -1.0F;
        return std::sqrt(spreadSq);
    };
    // Scan canonical NW4C 3x4 starts (c0, c3, c25+3k) and pick the invertible
    // read candidate with the largest spatial translation spread (> 1.0) so a
    // zero-translation NormMtx at c3..c5 never shadows world positions in c25..c27.
    constexpr float kMinSpatialSpread = 1.0F;
    size_t bestSpreadRow = kPlaceRows;
    float bestSpread = -1.0F;
    size_t fallbackRow = kPlaceRows;
    const auto considerCandidate = [&](size_t start) noexcept -> float {
        if (start + 3U > kPlaceRows) return -1.0F;
        if (!rowDiffers(start) && !rowDiffers(start + 1U) && !rowDiffers(start + 2U)) return -1.0F;
        if (!matrixRead(start) || !invertible(start)) return -1.0F;
        const float spread = translationSpread(start);
        if (spread < 0.0F) return -1.0F;
        if (fallbackRow == kPlaceRows) {
            fallbackRow = start;
        }
        if (spread > kMinSpatialSpread && spread > bestSpread + 1.0e-3F) {
            bestSpread = spread;
            bestSpreadRow = start;
        }
        return spread;
    };
    (void)considerCandidate(0U);
    (void)considerCandidate(3U);
    for (size_t start = 25U; start + 3U <= kPlaceRows; start += 3U) {
        const float spread = considerCandidate(start);
        if (spread > kMinSpatialSpread) {
            break;
        }
    }
    if (bestSpreadRow == kPlaceRows) {
        for (size_t row = 0U; row < kPlaceRows;) {
            if (!rowDiffers(row)) {
                ++row;
                continue;
            }
            size_t end = row;
            while (end < kPlaceRows && rowDiffers(end)) ++end;
            if (end == row + 1U && row + 2U < kPlaceRows && rowDiffers(row + 2U)) {
                end = row + 3U;
                while (end < kPlaceRows && rowDiffers(end)) ++end;
            }
            if (end - row <= 3U) {
                for (size_t start = row + 1U; start-- > 0U && start + 3U >= end;) {
                    bool cleanSlice = true;
                    for (size_t k = start; k < start + 3U; ++k) {
                        if (k >= kPlaceRows || (rowDiffers(k) && (k < row || k >= end))) {
                            cleanSlice = false;
                            break;
                        }
                    }
                    if (cleanSlice) {
                        (void)considerCandidate(start);
                    }
                }
            } else if (LongRunPlaceEnabled()) {
                for (size_t start = row; start + 3U <= end; start += 3U) {
                    (void)considerCandidate(start);
                }
            }
            row = end;
        }
    }
    const size_t firstRow = bestSpreadRow != kPlaceRows ? bestSpreadRow : fallbackRow;
    if (firstRow == kPlaceRows) return false;
    VisualPreparedViews localViews;
    VisualPreparedViews& views = preparedViews != nullptr ? *preparedViews : localViews;
    if (!views.ResolvePlace(previous, current)) return false;
    const PlaceView& previousView = *views.PreviousPlace;
    const PlaceView& currentView = *views.CurrentPlace;

    static thread_local PlacePairingScratch scratch;
    scratch.Previous[0].resize(previousCount);
    scratch.Current[0].resize(currentCount);
    // For NW4C indexed bone-palette draws (minIndexedRow == 25), transform the
    // cached model-space vertex anchor through M_skin[firstRow] so a distal
    // bone's inverse-bind offset does not create phantom translation spikes
    // that defeat 2-instance pairing. Rigid/non-indexed draws stay untouched.
    const bool applySkinnedAnchor =
        minIndexedRow == 25U && firstRow >= 25U && ((firstRow - 25U) % 3U) == 0U;
    std::array<std::array<float, 3>, kPlacePairingMaxGroup> prevAnchors{};
    std::array<std::array<float, 3>, kPlacePairingMaxGroup> curAnchors{};
    bool allGroupAnchored = applySkinnedAnchor;
    if (applySkinnedAnchor) {
        for (size_t n = 0; n < previousCount; ++n) {
            const auto anc = Nw4cSkinnedVertexAnchor(
                previousDraws[previousIndices[n].second], firstRow, leadReads);
            if (!anc.has_value()) {
                allGroupAnchored = false;
                break;
            }
            prevAnchors[n] = *anc;
        }
        if (allGroupAnchored) {
            for (size_t n = 0; n < currentCount; ++n) {
                const auto anc = Nw4cSkinnedVertexAnchor(
                    currentDraws[currentIndices[n].second], firstRow, leadReads);
                if (!anc.has_value()) {
                    allGroupAnchored = false;
                    break;
                }
                curAnchors[n] = *anc;
            }
        }
    }
    for (size_t n = 0; n < previousCount; ++n) {
        if (!MatrixPlaceWorld(&previousDraws[previousIndices[n].second].VertexShader.Uniforms.Floats[firstRow],
                              scratch.Previous[0][n]) ||
            (allGroupAnchored && !ApplyDrawPlaceAnchor(scratch.Previous[0][n], prevAnchors[n]))) {
            return false;
        }
    }
    for (size_t n = 0; n < currentCount; ++n) {
        if (!MatrixPlaceWorld(&currentDraws[currentIndices[n].second].VertexShader.Uniforms.Floats[firstRow],
                              scratch.Current[0][n]) ||
            (allGroupAnchored && !ApplyDrawPlaceAnchor(scratch.Current[0][n], curAnchors[n]))) {
            return false;
        }
    }
    // Most groups keep their order from step to step. Check reading 0
    // (world-space transform) diagonal first so quiet groups exit without
    // computing reading 1 (MatrixPlace) or either N x N cost matrix.
    constexpr float kOrderKeptQuietCost = 4.0F;
    if (currentCount == previousCount) {
        bool orderFits0 = true;
        for (size_t n = 0; n < currentCount; ++n) {
            if (PlaceCost(scratch.Current[0][n], scratch.Previous[0][n]) > kOrderKeptQuietCost) {
                orderFits0 = false;
                break;
            }
        }
        if (orderFits0) {
            ++gPlacePairingStats.Groups;
            ++gPlacePairingStats.OrderKept;
            return false;
        }
    }
    scratch.Previous[1].resize(previousCount);
    scratch.Current[1].resize(currentCount);
    for (size_t n = 0; n < previousCount; ++n) {
        if (!MatrixPlace(&previousDraws[previousIndices[n].second].VertexShader.Uniforms.Floats[firstRow],
                         previousView, scratch.Previous[1][n]) ||
            (allGroupAnchored && !ApplyDrawPlaceAnchor(scratch.Previous[1][n], prevAnchors[n]))) {
            return false;
        }
    }
    for (size_t n = 0; n < currentCount; ++n) {
        if (!MatrixPlace(&currentDraws[currentIndices[n].second].VertexShader.Uniforms.Floats[firstRow],
                         currentView, scratch.Current[1][n]) ||
            (allGroupAnchored && !ApplyDrawPlaceAnchor(scratch.Current[1][n], curAnchors[n]))) {
            return false;
        }
    }
    ++gPlacePairingStats.Groups;
    if (currentCount == previousCount) {
        bool orderFits1 = true;
        for (size_t n = 0; n < currentCount; ++n) {
            if (PlaceCost(scratch.Current[1][n], scratch.Previous[1][n]) > kOrderKeptQuietCost) {
                orderFits1 = false;
                break;
            }
        }
        if (orderFits1) {
            ++gPlacePairingStats.OrderKept;
            return false;
        }
    }
    // Cost matrices under both readings; the group takes the one whose
    // closest pairs are closer.
    float totals[2] = {0.0F, 0.0F};
    for (size_t reading = 0; reading < 2U; ++reading) {
        auto& cost = scratch.Cost[reading];
        cost.resize(currentCount * previousCount);
        for (size_t c = 0; c < currentCount; ++c) {
            float best = std::numeric_limits<float>::max();
            for (size_t p = 0; p < previousCount; ++p) {
                const float value = PlaceCost(scratch.Current[reading][c], scratch.Previous[reading][p]);
                cost[c * previousCount + p] = value;
                best = std::min(best, value);
            }
            totals[reading] += std::min(best, 1.0e6F);
        }
    }
    const size_t bestReading = totals[1] < totals[0] ? 1U : 0U;
    const auto& cost = scratch.Cost[bestReading];
    const auto& currentPlaces = scratch.Current[bestReading];
    const auto& previousPlaces = scratch.Previous[bestReading];
    auto& closest = scratch.Closest;
    closest.resize(currentCount);
    bool hasOrderSwapCycle = false;
    if (currentCount == previousCount) {
        auto& bestPrev = scratch.BestPrev;
        bestPrev.resize(currentCount);
        for (size_t c = 0; c < currentCount; ++c) {
            const float* rowCost = cost.data() + c * previousCount;
            size_t bestP = c;
            float minRowCost = rowCost[c];
            for (size_t p = 0; p < previousCount; ++p) {
                if (rowCost[p] < minRowCost) {
                    minRowCost = rowCost[p];
                    bestP = p;
                }
            }
            closest[c] = minRowCost;
            // Break near-ties in favour of the diagonal so identical distances
            // do not form spurious cycles.
            bestPrev[c] = (rowCost[c] <= minRowCost + 1.0F) ? static_cast<uint32_t>(c) : static_cast<uint32_t>(bestP);
        }
        // Detect any directed cycle of length >= 2 in c -> bestPrev[c] whose
        // cyclic cost strictly beats keeping the guest's draw order. Uniform
        // translations of a row collapse into a self-loop tree (no cycle of
        // length >= 2), while swapped or rotated blocks/actors form a genuine
        // improving cycle and must be re-paired instead of cross-blending.
        auto& stamp = scratch.CycleStamp;
        stamp.assign(currentCount, 0U);
        for (size_t start = 0; start < currentCount && !hasOrderSwapCycle; ++start) {
            if (stamp[start] != 0U) continue;
            const uint32_t mark = static_cast<uint32_t>(start + 1U);
            uint32_t u = static_cast<uint32_t>(start);
            while (stamp[u] == 0U) {
                stamp[u] = mark;
                u = bestPrev[u];
            }
            if (stamp[u] == mark && bestPrev[u] != u) {
                float cycleCost = 0.0F;
                float diagCost = 0.0F;
                uint32_t v = u;
                do {
                    const uint32_t next = bestPrev[v];
                    cycleCost += cost[static_cast<size_t>(v) * previousCount + next];
                    diagCost += cost[static_cast<size_t>(v) * previousCount + v];
                    v = next;
                } while (v != u);
                if (cycleCost + 2.0F < diagCost) {
                    hasOrderSwapCycle = true;
                }
            }
        }
    } else {
        for (size_t c = 0; c < currentCount; ++c) {
            closest[c] = *std::min_element(
                cost.begin() + static_cast<std::ptrdiff_t>(c * previousCount),
                cost.begin() + static_cast<std::ptrdiff_t>((c + 1U) * previousCount));
        }
    }
    const size_t pairable = std::min(currentCount, previousCount);
    // For a 2-draw group, picking index 1 selects the outlier instead of the
    // quiet member (e.g. two identical stacked actors where one blinks into
    // another key and the remaining outlier sits 130 units away), inflating
    // threshold to kPlaceMaxThreshold and forcing a cross-actor blend.
    const size_t medianIdx = pairable == 2U ? 0U : pairable / 2U;
    std::nth_element(closest.begin(), closest.begin() + static_cast<std::ptrdiff_t>(medianIdx), closest.end());
    const float threshold =
        pairable <= 1U ? kPlaceMinThreshold
                       : std::clamp(4.0F * closest[medianIdx], kPlaceMinThreshold, kPlaceMaxThreshold);
    PlaceMoveHistoryState* const activeMoveState =
        moveState != nullptr ? moveState : &gPlaceMoveState;
    const PlaceMoveHistory& moveHistory = activeMoveState->History;
    PlaceMoveHistory& moveBuilding = activeMoveState->Building;
    const bool hasPrevHistory = moveHistory.Sequence == previous.Sequence;
    const auto recordPairVelocity = [&](size_t c, size_t p, size_t currentIndex) noexcept {
        if (currentIndex >= moveBuilding.Delta.size() || currentIndex >= moveBuilding.Known.size()) return;
        const std::array<float, 3> delta{
            currentPlaces[c].Translation[0] - previousPlaces[p].Translation[0],
            currentPlaces[c].Translation[1] - previousPlaces[p].Translation[1],
            currentPlaces[c].Translation[2] - previousPlaces[p].Translation[2],
        };
        const float distSq = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
        if (distSq >= 15.0F * 15.0F) {
            moveBuilding.Delta[currentIndex] = delta;
            moveBuilding.Known[currentIndex] = 1U;
            moveBuilding.HasEntries = true;
        }
    };
    if (currentCount == previousCount && !hasOrderSwapCycle) {
        const auto& bestPrev = scratch.BestPrev;
        bool orderFits = true;
        // Count draws with distinct off-diagonal nearest neighbours that are
        // dramatically closer than their same-index partner. A uniform moving
        // row ([100,110,120,130] -> [130,140,150,160]) collapses onto a single
        // tail neighbour (<= 1 distinct bestPrev), whereas a shifted sequence
        // ([0,1,2,3] -> [1,2,3,4] when one coin/Goomba leaves and another enters)
        // matches >= 2 distinct off-diagonal partners.
        const float medianClosest = closest[medianIdx];
        const float outlierDiagFloor = std::max(45.0F, 3.0F * medianClosest);
        const float outlierBestCeil = std::max(kPlaceMinThreshold, 1.5F * medianClosest);
        size_t shiftedDistinct = 0U;
        uint32_t firstShiftedPrev = ~uint32_t{0};
        for (size_t n = 0; n < currentCount && orderFits; ++n) {
            const float diagCost = cost[n * previousCount + n];
            if (diagCost > threshold) {
                orderFits = false;
                break;
            }
            if (bestPrev[n] != n) {
                const float bestCost = cost[n * previousCount + bestPrev[n]];
                if (bestCost <= threshold && diagCost > kPlaceMinThreshold && bestCost * 3.0F + 4.0F < diagCost) {
                    // A single large diagonal outlier (e.g. one coin collected
                    // on a moving platform while another enters the frustum at
                    // the tail of the same group, shifting only one active
                    // neighbour across ~80-100 world units while the rest of
                    // the group barely moved) must not stay in ordinal order.
                    if (diagCost > outlierDiagFloor && bestCost <= outlierBestCeil) {
                        orderFits = false;
                        break;
                    }
                    if (shiftedDistinct == 0U) {
                        firstShiftedPrev = bestPrev[n];
                        shiftedDistinct = 1U;
                    } else if (bestPrev[n] != firstShiftedPrev) {
                        shiftedDistinct = 2U;
                        orderFits = false;
                        break;
                    }
                }
            }
        }
        if (orderFits) {
            for (size_t n = 0; n < currentCount; ++n) {
                const size_t previousIndex = previousIndices[n].second;
                const size_t currentIndex = currentIndices[n].second;
                if (HaveMatchingStructuralLayout(previousDraws[previousIndex], currentDraws[currentIndex])) {
                    recordPairVelocity(n, n, currentIndex);
                }
            }
            ++gPlacePairingStats.OrderKept;
            return false;
        }
    }
    const auto candidateOrder = [](const PlacePairingScratch::Candidate& x, const PlacePairingScratch::Candidate& y) {
        if (x.Cost != y.Cost) return x.Cost < y.Cost;
        if (x.Current != y.Current) return x.Current < y.Current;
        return x.Previous < y.Previous;
    };
    auto& candidates = scratch.Candidates;
    candidates.clear();
    for (size_t c = 0; c < currentCount; ++c)
        for (size_t p = 0; p < previousCount; ++p)
            if (cost[c * previousCount + p] <= threshold)
                candidates.push_back({cost[c * previousCount + p], static_cast<uint32_t>(c), static_cast<uint32_t>(p)});
    // Closest first; equal costs by index, so two groups with the same rows
    // (the two passes of the shadow volumes) get the same pairs.
    std::sort(candidates.begin(), candidates.end(), candidateOrder);
    scratch.CurrentTaken.assign(currentCount, 0U);
    scratch.PreviousTaken.assign(previousCount, 0U);
    const auto pairSortedCandidates = [&]() {
        for (const auto& candidate : candidates) {
            if (scratch.CurrentTaken[candidate.Current] || scratch.PreviousTaken[candidate.Previous]) continue;
            const size_t previousIndex = previousIndices[candidate.Previous].second;
            const size_t currentIndex = currentIndices[candidate.Current].second;
            if (!HaveMatchingStructuralLayout(previousDraws[previousIndex], currentDraws[currentIndex])) continue;
            scratch.CurrentTaken[candidate.Current] = 1U;
            scratch.PreviousTaken[candidate.Previous] = 1U;
            previousByCurrent[currentIndex] = VisualDrawMatch{previousIndex, kind, false, false};
            recordPairVelocity(candidate.Current, candidate.Previous, currentIndex);
            ++matches;
            ++gPlacePairingStats.Pairs;
            if (candidate.Current != candidate.Previous) ++gPlacePairingStats.Reordered;
        }
    };
    pairSortedCandidates();

    // Pass 2 (clear-winner + velocity-predicted outlier pairing): when a group
    // is dominated by stationary copies (median clamps `threshold` down to
    // kPlaceMinThreshold = 24), pair remaining unambiguous fast-moving draws
    // either within the static radius (<65 models, <60 stencil) or along their
    // confirmed/bootstrapped world-space velocity trajectory (up to
    // kPlaceMaxThreshold = 200 units/tick) without relaxing stationary checks.
    bool hasFreeCurrent = false;
    for (size_t c = 0; c < currentCount; ++c) {
        if (!scratch.CurrentTaken[c]) {
            hasFreeCurrent = true;
            break;
        }
    }
    bool hasFreePrevious = false;
    if (hasFreeCurrent) {
        for (size_t p = 0; p < previousCount; ++p) {
            if (!scratch.PreviousTaken[p]) {
                hasFreePrevious = true;
                break;
            }
        }
    }
    if (hasFreeCurrent && hasFreePrevious) {
        const bool isStencil = StencilDraw(lead);
        const float outlierMaxCost = isStencil ? 90.0F : 160.0F;
        // Coins in tight rows/squares sit ~75-85 world units apart; keep the
        // static outlier pairing radius below that while still pairing
        // fast-bouncing coins popping out of flowers/blocks (~45 units/step).
        const float outlierMaxDist = isStencil ? 60.0F : 65.0F;
        const float outlierMaxDistSq = outlierMaxDist * outlierMaxDist;
        constexpr float kOutlierClearRatio = 0.65F;
        const float velMaxScaleCost = isStencil ? 12.0F : 25.0F;
        struct Pass2Eval {
            float EffectiveCost = std::numeric_limits<float>::max();
            bool Eligible = false;
        };
        const auto evalPass2Pair = [&](size_t c, size_t p) noexcept -> Pass2Eval {
            Pass2Eval ev;
            const float rawCost = cost[c * previousCount + p];
            ev.EffectiveCost = rawCost;
            const float dx = currentPlaces[c].Translation[0] - previousPlaces[p].Translation[0];
            const float dy = currentPlaces[c].Translation[1] - previousPlaces[p].Translation[1];
            const float dz = currentPlaces[c].Translation[2] - previousPlaces[p].Translation[2];
            const float distSq = dx * dx + dy * dy + dz * dz;
            if (rawCost <= outlierMaxCost && distSq <= outlierMaxDistSq) {
                ev.Eligible = true;
            }
            if (hasPrevHistory) {
                const size_t prevIdx = previousIndices[p].second;
                if (prevIdx < moveHistory.Known.size() && moveHistory.Known[prevIdx] != 0U) {
                    const auto& vPrev = moveHistory.Delta[prevIdx];
                    const float vPrevSq =
                        vPrev[0] * vPrev[0] + vPrev[1] * vPrev[1] + vPrev[2] * vPrev[2];
                    if (vPrevSq >= 20.0F * 20.0F &&
                        distSq <= kPlaceMaxThreshold * kPlaceMaxThreshold) {
                        const float dotProd = dx * vPrev[0] + dy * vPrev[1] + dz * vPrev[2];
                        if (dotProd > 0.0F) {
                            const float ex = dx - vPrev[0];
                            const float ey = dy - vPrev[1];
                            const float ez = dz - vPrev[2];
                            const float predErrSq = ex * ex + ey * ey + ez * ez;
                            const bool tentative = moveHistory.Known[prevIdx] == 2U;
                            const float maxPredErr = (tentative || isStencil) ? 35.0F : 40.0F;
                            if (predErrSq <= maxPredErr * maxPredErr) {
                                float rawDist = 0.0F;
                                float scaleCost = 0.0F;
                                float rotCost = 0.0F;
                                (void)PlaceCostParts(currentPlaces[c], previousPlaces[p],
                                                     &rawDist, &scaleCost, &rotCost);
                                const float predErr = std::sqrt(predErrSq);
                                const float predCost = predErr + scaleCost + rotCost;
                                if (rawDist <= kPlaceMaxThreshold &&
                                    scaleCost <= velMaxScaleCost &&
                                    predCost <= outlierMaxCost) {
                                    ev.EffectiveCost = std::min(rawCost, predCost);
                                    ev.Eligible = true;
                                }
                            }
                        }
                    }
                }
            }
            return ev;
        };
        candidates.clear();
        for (size_t c = 0; c < currentCount; ++c) {
            if (scratch.CurrentTaken[c]) continue;
            float bestCost = std::numeric_limits<float>::max();
            float secondCost = std::numeric_limits<float>::max();
            size_t bestP = previousCount;
            bool bestEligible = false;
            for (size_t p = 0; p < previousCount; ++p) {
                if (scratch.PreviousTaken[p]) continue;
                const Pass2Eval ev = evalPass2Pair(c, p);
                if (ev.EffectiveCost < bestCost) {
                    secondCost = bestCost;
                    bestCost = ev.EffectiveCost;
                    bestP = p;
                    bestEligible = ev.Eligible;
                } else if (ev.EffectiveCost < secondCost) {
                    secondCost = ev.EffectiveCost;
                }
            }
            if (bestP == previousCount || !bestEligible || bestCost > outlierMaxCost) continue;
            if (secondCost < std::numeric_limits<float>::max() && bestCost > kOutlierClearRatio * secondCost) continue;
            float revBestCost = std::numeric_limits<float>::max();
            float revSecondCost = std::numeric_limits<float>::max();
            size_t revBestC = currentCount;
            for (size_t c2 = 0; c2 < currentCount; ++c2) {
                if (scratch.CurrentTaken[c2]) continue;
                const float value = evalPass2Pair(c2, bestP).EffectiveCost;
                if (value < revBestCost) {
                    revSecondCost = revBestCost;
                    revBestCost = value;
                    revBestC = c2;
                } else if (value < revSecondCost) {
                    revSecondCost = value;
                }
            }
            if (revBestC != c) continue;
            if (revSecondCost < std::numeric_limits<float>::max() && bestCost > kOutlierClearRatio * revSecondCost) {
                continue;
            }
            candidates.push_back({bestCost, static_cast<uint32_t>(c), static_cast<uint32_t>(bestP)});
        }
        if (!candidates.empty()) {
            std::sort(candidates.begin(), candidates.end(), candidateOrder);
            pairSortedCandidates();
        }

        // Cold-start frustum pop-in bootstrap (1-frame confirmation):
        // Do NOT pair or blend frame k+1 (zero 1-frame cross-pair risk), but
        // record a tentative delta for mutual-nearest remaining pairs with
        // rawDist in (outlierMaxDist, 160] and scaleCost <= 12 when no prior
        // history existed. On frame k+2, collinear continuation confirms it.
        constexpr float kBootstrapMaxDist = 160.0F;
        constexpr float kBootstrapMaxScaleCost = 12.0F;
        for (size_t c = 0; c < currentCount; ++c) {
            if (scratch.CurrentTaken[c]) continue;
            float bestCost = std::numeric_limits<float>::max();
            float secondCost = std::numeric_limits<float>::max();
            size_t bestP = previousCount;
            for (size_t p = 0; p < previousCount; ++p) {
                if (scratch.PreviousTaken[p]) continue;
                const float value = cost[c * previousCount + p];
                if (value < bestCost) {
                    secondCost = bestCost;
                    bestCost = value;
                    bestP = p;
                } else if (value < secondCost) {
                    secondCost = value;
                }
            }
            if (bestP == previousCount) continue;
            if (secondCost < std::numeric_limits<float>::max() && bestCost > kOutlierClearRatio * secondCost) continue;
            const size_t prevIdx = previousIndices[bestP].second;
            if (hasPrevHistory && prevIdx < moveHistory.Known.size() && moveHistory.Known[prevIdx] != 0U) {
                continue;
            }
            const size_t curIdx = currentIndices[c].second;
            if (curIdx >= moveBuilding.Delta.size() || curIdx >= moveBuilding.Known.size()) continue;
            if (!HaveMatchingStructuralLayout(previousDraws[prevIdx], currentDraws[curIdx])) continue;
            float revBestCost = std::numeric_limits<float>::max();
            float revSecondCost = std::numeric_limits<float>::max();
            size_t revBestC = currentCount;
            for (size_t c2 = 0; c2 < currentCount; ++c2) {
                if (scratch.CurrentTaken[c2]) continue;
                const float value = cost[c2 * previousCount + bestP];
                if (value < revBestCost) {
                    revSecondCost = revBestCost;
                    revBestCost = value;
                    revBestC = c2;
                } else if (value < revSecondCost) {
                    revSecondCost = value;
                }
            }
            if (revBestC != c) continue;
            if (revSecondCost < std::numeric_limits<float>::max() && bestCost > kOutlierClearRatio * revSecondCost) {
                continue;
            }
            float rawDist = 0.0F;
            float scaleCost = 0.0F;
            (void)PlaceCostParts(currentPlaces[c], previousPlaces[bestP], &rawDist, &scaleCost);
            if (rawDist > outlierMaxDist && rawDist <= kBootstrapMaxDist &&
                scaleCost <= kBootstrapMaxScaleCost) {
                for (size_t k = 0; k < 3U; ++k) {
                    moveBuilding.Delta[curIdx][k] =
                        currentPlaces[c].Translation[k] - previousPlaces[bestP].Translation[k];
                }
                moveBuilding.Known[curIdx] = 2U;
                moveBuilding.HasEntries = true;
            }
        }
    }
    // Every draw of the group is settled here: the unpaired ones are kept
    // from the later passes, which would pair them by order again.
    for (size_t n = 0; n < currentCount; ++n) {
        currentMatched[currentIndices[n].second] = 1U;
        if (!scratch.CurrentTaken[n]) ++gPlacePairingStats.Unpaired;
    }
    for (size_t n = 0; n < previousCount; ++n) previousMatched[previousIndices[n].second] = 1U;
    return true;
}

template <typename PreviousIdentities, typename CurrentIdentities>
void MatchEqualCardinalityGroups(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    const uint8_t* previousExcluded,
    VisualMatchingScratch& scratch,
    std::vector<std::optional<VisualDrawMatch>>& previousByCurrent,
    const PreviousIdentities& previousIdentities,
    const CurrentIdentities& currentIdentities, VisualDrawMatchKind uniqueKind,
    VisualDrawMatchKind repeatedKind, size_t& uniqueMatches,
    size_t& repeatedMatches, size_t* ambiguousPrevious,
    size_t* ambiguousCurrent,
    VisualPreparedViews* preparedViews = nullptr,
    PlaceMoveHistoryState* moveState = nullptr) {
    uint8_t* const previousMatched = scratch.PreviousMatched.data();
    uint8_t* const currentMatched = scratch.CurrentMatched.data();
    CollectVisualKeys(previous.Draws.size(), current.Draws.size(), previousExcluded, previousMatched,
                      currentMatched, previousIdentities, currentIdentities, scratch);
    const auto* const previousDraws = previous.Draws.data();
    const auto* const currentDraws = current.Draws.data();
    ForEachCommonVisualGroup(scratch.PreviousKeys, scratch.CurrentKeys,
                             [&](std::span<const VisualKeyedDraw> previousIndices,
                                 std::span<const VisualKeyedDraw> currentIndices) {
        // Groups of equal draws (shadow volumes, see-through models) pair by
        // place, also when the group grew or shrank by one.
        if (repeatedKind == VisualDrawMatchKind::StrictOrdinal &&
            PairGroupByPlace(previous, current, previousIndices, currentIndices, previousByCurrent,
                             previousMatched, currentMatched, repeatedKind, repeatedMatches,
                             preparedViews, moveState)) {
            return;
        }
        if (previousIndices.size() != currentIndices.size()) {
            if (ambiguousPrevious != nullptr && previousIndices.size() > 1U) {
                *ambiguousPrevious += previousIndices.size();
            }
            if (ambiguousCurrent != nullptr && currentIndices.size() > 1U) {
                *ambiguousCurrent += currentIndices.size();
            }
            return;
        }
        const bool unique = currentIndices.size() == 1U;
        const auto kind = unique ? uniqueKind : repeatedKind;
        for (size_t ordinal = 0; ordinal < currentIndices.size(); ++ordinal) {
            const size_t previousIndex = previousIndices[ordinal].second;
            const size_t currentIndex = currentIndices[ordinal].second;
            if (!HaveMatchingStructuralLayout(previousDraws[previousIndex], currentDraws[currentIndex])) {
                continue;
            }
            previousByCurrent[currentIndex] = VisualDrawMatch{previousIndex, kind, unique, true};
            previousMatched[previousIndex] = 1U;
            currentMatched[currentIndex] = 1U;
            if (unique) {
                ++uniqueMatches;
            } else {
                ++repeatedMatches;
            }
        }
    });
}

bool IsBetterAlignment(const VisualAlignmentCell& candidate,
                       const VisualAlignmentCell& current) {
    if (candidate.Matches != current.Matches) {
        return candidate.Matches > current.Matches;
    }
    if (candidate.Cost != current.Cost) {
        return candidate.Cost < current.Cost;
    }
    return candidate.Action > current.Action;
}

// SM3DL_INTERP_MATCH_STATS=1 (desktop): the alignment tables of
// MatchMonotonicGroups (cells per transition and the largest group), printed
// every 120 transitions. The console showed 15 to 20 ms of matching per
// picture on the Special 8 map (rt_match_ms, third run).
struct MonotonicAlignmentStats {
    uint64_t Nanoseconds = 0;
    uint64_t Cells = 0;
    uint64_t Groups = 0;
    size_t LargestPrevious = 0;
    size_t LargestCurrent = 0;
};
MonotonicAlignmentStats gMonotonicStats;
bool MonotonicStatsEnabled() {
#if defined(__SWITCH__)
    return false;
#else
    static const bool enabled = [] {
        const char* value = std::getenv("SM3DL_INTERP_MATCH_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
#endif
}
void CountMonotonicAlignment(size_t previousCount, size_t currentCount) {
    if (!MonotonicStatsEnabled()) return;
    gMonotonicStats.Cells += static_cast<uint64_t>(previousCount) * currentCount;
    ++gMonotonicStats.Groups;
    if (previousCount * currentCount > gMonotonicStats.LargestPrevious * gMonotonicStats.LargestCurrent) {
        gMonotonicStats.LargestPrevious = previousCount;
        gMonotonicStats.LargestCurrent = currentCount;
    }
}
void ReportMonotonicAlignment() {
    if (!MonotonicStatsEnabled()) return;
    static uint64_t transitions = 0;
    if (++transitions % 120U != 0U) return;
    std::fprintf(stderr, "SM3DL_INTERP_MATCH_STATS transitions=%llu align_ms_per=%.3f cells_per=%.0f groups_per=%.1f largest=%zux%zu\n",
                 static_cast<unsigned long long>(transitions),
                 static_cast<double>(gMonotonicStats.Nanoseconds) / 1.0e6 / 120.0,
                 static_cast<double>(gMonotonicStats.Cells) / 120.0,
                 static_cast<double>(gMonotonicStats.Groups) / 120.0, gMonotonicStats.LargestPrevious,
                 gMonotonicStats.LargestCurrent);
    gMonotonicStats = {};
}

// Groups larger than this many cells are aligned in a band around the
// diagonal (AlignBanded). On the Special 8 map about 100 draws of one kind
// differ by one between two steps: the full table (106 x 107 cells, each
// comparing the draws' 96 uniform registers) took 15 to 20 ms of the render
// thread per picture on the console (rt_match_ms, third run).
constexpr size_t kFullAlignmentCells = 1024U;
// Half-width of the band beyond the two groups' size difference.
constexpr size_t kAlignmentBand = 8U;

bool FullAlignmentForced() {
#if defined(__SWITCH__)
    return false;
#else
    // SM3DL_INTERP_FULL_ALIGNMENT=1 (desktop A/B test): every group aligned
    // over the whole table.
    static const bool forced = [] {
        const char* value = std::getenv("SM3DL_INTERP_FULL_ALIGNMENT");
        return value != nullptr && value[0] == '1';
    }();
    return forced;
#endif
}

std::array<uint64_t, 2> ComputeGroupActiveUniformRows(
    const Sm3dlPicaVulkanDrawPlan* previousDraws,
    std::span<const VisualKeyedDraw> previousIndices,
    const Sm3dlPicaVulkanDrawPlan* currentDraws,
    std::span<const VisualKeyedDraw> currentIndices,
    bool nw4cView) noexcept {
    std::array<uint64_t, 2> activeRows{};
    const auto& refPlan = previousDraws[previousIndices[0].second];
    const auto& ref = refPlan.VertexShader.Uniforms.Floats;
    static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(ref)>> == 96U);
    const size_t limit = std::min(ref.size(), nw4cView ? size_t{0x5DU} : size_t{0x5CU});
    const size_t tailStart = nw4cView ? size_t{0x59U} : size_t{0x5AU};
    const auto accumulate = [&](const Sm3dlPicaVulkanDrawPlan& drawPlan) noexcept {
        const auto& floats = drawPlan.VertexShader.Uniforms.Floats;
        const uint32_t activePages = ActiveVertexFloatPageMask(refPlan, drawPlan);
        for (uint32_t pages = activePages & 0x003FFFFFU; pages != 0U;
             pages &= pages - 1U) {
            const size_t index = static_cast<size_t>(std::countr_zero(pages)) * 4U;
            const uint32_t mask = DiffFloatRows4Mask(&ref[index], &floats[index]);
            if (mask != 0U) {
                activeRows[index >> 6U] |= static_cast<uint64_t>(mask) << (index & 63U);
            }
        }
        if ((activePages & (uint32_t{1U} << 22U)) != 0U &&
            !SameFloatRowBits(ref[0x58U], floats[0x58U])) {
            activeRows[0x58U >> 6U] |= uint64_t{1} << (0x58U & 63U);
        }
        for (size_t tail = tailStart; tail < limit; ++tail) {
            if ((activePages & (uint32_t{1U} << (tail >> 2U))) != 0U &&
                !SameFloatRowBits(ref[tail], floats[tail])) {
                activeRows[tail >> 6U] |= uint64_t{1} << (tail & 63U);
            }
        }
    };
    for (size_t i = 1U; i < previousIndices.size(); ++i) {
        accumulate(previousDraws[previousIndices[i].second]);
    }
    for (size_t j = 0U; j < currentIndices.size(); ++j) {
        accumulate(currentDraws[currentIndices[j].second]);
    }
    return activeRows;
}

// The alignment of MatchMonotonicGroups restricted to the cells (i, j) with
// i + lo <= j <= i + hi, lo = min(0, m - n) - band, hi = max(0, m - n) + band
// (n previous, m current draws). The end cell is always inside the band; the
// result equals the full table's whenever the best alignment stays inside it,
// which it does when a few draws of a long run appear or vanish between two
// steps. Cells outside the band are unreachable.
template <typename Compatible>
void AlignBanded(std::span<const VisualKeyedDraw> previousIndices, std::span<const VisualKeyedDraw> currentIndices,
                 const Sm3dlPicaVulkanDrawPlan* previousDraws, const Sm3dlPicaVulkanDrawPlan* currentDraws,
                 size_t previousDrawCount, size_t currentDrawCount, Compatible compatible,
                 bool allCompatible, const std::array<uint64_t, 2>* activeRows,
                 std::vector<VisualAlignmentCell>& cells) {
    const size_t n = previousIndices.size();
    const size_t m = currentIndices.size();
    const size_t rowWidth = m + 1U;
    const std::ptrdiff_t difference = static_cast<std::ptrdiff_t>(m) - static_cast<std::ptrdiff_t>(n);
    const std::ptrdiff_t lo = std::min<std::ptrdiff_t>(0, difference) - static_cast<std::ptrdiff_t>(kAlignmentBand);
    const std::ptrdiff_t hi = std::max<std::ptrdiff_t>(0, difference) + static_cast<std::ptrdiff_t>(kAlignmentBand);
    VisualAlignmentCell unreachable;
    unreachable.Unreachable = 1U;
    cells.assign((n + 1U) * rowWidth, unreachable);
    VisualAlignmentCell* const table = cells.data();
    table[0] = VisualAlignmentCell{};
    for (size_t j = 1; j <= m && static_cast<std::ptrdiff_t>(j) <= hi; ++j) {
        table[j] = VisualAlignmentCell{};
        table[j].Action = 2U;
    }
    for (size_t i = 1; i <= n && -static_cast<std::ptrdiff_t>(i) >= lo; ++i) {
        table[i * rowWidth] = VisualAlignmentCell{};
        table[i * rowWidth].Action = 1U;
    }
    for (size_t i = 1; i <= n; ++i) {
        const std::ptrdiff_t first = std::max<std::ptrdiff_t>(1, static_cast<std::ptrdiff_t>(i) + lo);
        const std::ptrdiff_t last = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(m),
                                                             static_cast<std::ptrdiff_t>(i) + hi);
        if (first > last) continue;
        const size_t previousIndex = previousIndices[i - 1U].second;
        const auto& previousDraw = previousDraws[previousIndex];
        const double previousOrder =
            (static_cast<double>(previousIndex) + 0.5) / std::max<size_t>(previousDrawCount, 1U);
        VisualAlignmentCell* const row = table + i * rowWidth;
        const VisualAlignmentCell* const above = row - rowWidth;
        for (std::ptrdiff_t signedJ = first; signedJ <= last; ++signedJ) {
            const size_t j = static_cast<size_t>(signedJ);
            VisualAlignmentCell best = unreachable;
            if (!above[j].Unreachable) {
                best = above[j];
                best.Action = 1U;
            }
            if (!row[j - 1U].Unreachable) {
                VisualAlignmentCell skipCurrent = row[j - 1U];
                skipCurrent.Action = 2U;
                if (best.Unreachable || IsBetterAlignment(skipCurrent, best)) best = skipCurrent;
            }
            const size_t currentIndex = currentIndices[j - 1U].second;
            const auto& currentDraw = currentDraws[currentIndex];
            if (!above[j - 1U].Unreachable && (allCompatible || compatible(previousDraw, currentDraw))) {
                VisualAlignmentCell match = above[j - 1U];
                ++match.Matches;
                const double currentOrder =
                    (static_cast<double>(currentIndex) + 0.5) / std::max<size_t>(currentDrawCount, 1U);
                const double delta = activeRows != nullptr
                                         ? NormalizedVertexUniformDeltaMasked(previousDraw, currentDraw, *activeRows)
                                         : NormalizedVertexUniformDelta(previousDraw, currentDraw);
                match.Cost += delta + std::abs(previousOrder - currentOrder);
                match.Action = 3U;
                if (best.Unreachable || IsBetterAlignment(match, best)) best = match;
            }
            row[j] = best;
        }
    }
}

template <typename PreviousIdentities, typename CurrentIdentities, typename Compatible>
void MatchMonotonicGroups(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    VisualMatchingScratch& scratch,
    std::vector<std::optional<VisualDrawMatch>>& previousByCurrent,
    const PreviousIdentities& previousIdentities, const CurrentIdentities& currentIdentities,
    Compatible compatible, VisualDrawMatchKind kind, size_t& matchCount) {
    const auto statsStart = MonotonicStatsEnabled() ? std::chrono::steady_clock::now()
                                                    : std::chrono::steady_clock::time_point{};
    struct StatsTimer {
        std::chrono::steady_clock::time_point Start;
        ~StatsTimer() {
            if (MonotonicStatsEnabled()) {
                gMonotonicStats.Nanoseconds += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start)
                        .count());
            }
        }
    } statsTimer{statsStart};
    uint8_t* const previousMatched = scratch.PreviousMatched.data();
    uint8_t* const currentMatched = scratch.CurrentMatched.data();
    CollectVisualKeys(previous.Draws.size(), current.Draws.size(), nullptr, previousMatched, currentMatched,
                      previousIdentities, currentIdentities, scratch);
    const auto* const previousDraws = previous.Draws.data();
    const auto* const currentDraws = current.Draws.data();
    const bool nw4cView = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    auto& cells = scratch.Cells;
    ForEachCommonVisualGroup(scratch.PreviousKeys, scratch.CurrentKeys,
                             [&](std::span<const VisualKeyedDraw> previousIndices,
                                 std::span<const VisualKeyedDraw> currentIndices) {
        const size_t previousCountTotal = previousIndices.size();
        const size_t currentCountTotal = currentIndices.size();
        const size_t rowWidth = currentCountTotal + 1U;
        CountMonotonicAlignment(previousCountTotal, currentCountTotal);
        bool allCompatible = false;
        bool useActiveRows = false;
        std::array<uint64_t, 2> activeRows{};
        if (previousCountTotal * currentCountTotal >= 8U) {
            const auto& refDraw = previousDraws[previousIndices[0].second];
            allCompatible = true;
            for (size_t i = 1U; i < previousCountTotal; ++i) {
                if (!compatible(refDraw, previousDraws[previousIndices[i].second])) {
                    allCompatible = false;
                    break;
                }
            }
            if (allCompatible) {
                for (size_t j = 0U; j < currentCountTotal; ++j) {
                    if (!compatible(refDraw, currentDraws[currentIndices[j].second])) {
                        allCompatible = false;
                        break;
                    }
                }
            }
            activeRows = ComputeGroupActiveUniformRows(
                previousDraws, previousIndices, currentDraws, currentIndices, nw4cView);
            useActiveRows = true;
        }
        if (previousCountTotal * currentCountTotal > kFullAlignmentCells && !FullAlignmentForced()) {
            AlignBanded(previousIndices, currentIndices, previousDraws, currentDraws, previous.Draws.size(),
                        current.Draws.size(), compatible, allCompatible,
                        useActiveRows ? &activeRows : nullptr, cells);
        } else {
        cells.assign((previousCountTotal + 1U) * rowWidth, VisualAlignmentCell{});
        VisualAlignmentCell* const table = cells.data();
        for (size_t previousCount = 1; previousCount <= previousCountTotal; ++previousCount) {
            table[previousCount * rowWidth].Action = 1U;
        }
        for (size_t currentCount = 1; currentCount <= currentCountTotal; ++currentCount) {
            table[currentCount].Action = 2U;
        }
        for (size_t previousCount = 1; previousCount <= previousCountTotal; ++previousCount) {
            const size_t previousIndex = previousIndices[previousCount - 1U].second;
            const auto& previousDraw = previousDraws[previousIndex];
            const double previousOrder =
                (static_cast<double>(previousIndex) + 0.5) /
                std::max<size_t>(previous.Draws.size(), 1U);
            VisualAlignmentCell* const row = table + previousCount * rowWidth;
            const VisualAlignmentCell* const above = row - rowWidth;
            for (size_t currentCount = 1; currentCount <= currentCountTotal; ++currentCount) {
                VisualAlignmentCell best = above[currentCount];
                best.Action = 1U;
                VisualAlignmentCell skipCurrent = row[currentCount - 1U];
                skipCurrent.Action = 2U;
                if (IsBetterAlignment(skipCurrent, best)) {
                    best = skipCurrent;
                }
                const size_t currentIndex = currentIndices[currentCount - 1U].second;
                const auto& currentDraw = currentDraws[currentIndex];
                if (allCompatible || compatible(previousDraw, currentDraw)) {
                    VisualAlignmentCell match = above[currentCount - 1U];
                    ++match.Matches;
                    // Spelled as before: -ffast-math must contract it alike.
                    const double currentOrder =
                        (static_cast<double>(currentIndex) + 0.5) /
                        std::max<size_t>(current.Draws.size(), 1U);
                    const double delta = useActiveRows
                                             ? NormalizedVertexUniformDeltaMasked(previousDraw, currentDraw, activeRows)
                                             : NormalizedVertexUniformDelta(previousDraw, currentDraw);
                    match.Cost += delta + std::abs(previousOrder - currentOrder);
                    match.Action = 3U;
                    if (IsBetterAlignment(match, best)) {
                        best = match;
                    }
                }
                row[currentCount] = best;
            }
        }
        }
        VisualAlignmentCell* const table = cells.data();

        size_t previousCount = previousCountTotal;
        size_t currentCount = currentCountTotal;
        while (previousCount != 0U || currentCount != 0U) {
            const uint8_t action = table[previousCount * rowWidth + currentCount].Action;
            if (action == 3U) {
                const size_t previousIndex = previousIndices[previousCount - 1U].second;
                const size_t currentIndex = currentIndices[currentCount - 1U].second;
                previousByCurrent[currentIndex] = VisualDrawMatch{previousIndex, kind, false, false};
                previousMatched[previousIndex] = 1U;
                currentMatched[currentIndex] = 1U;
                ++matchCount;
                --previousCount;
                --currentCount;
            } else if (action == 2U) {
                --currentCount;
            } else if (action == 1U) {
                --previousCount;
            } else {
                break;
            }
        }
    });
}

VisualNativeKey MakeVisualNativeKey(const Sm3dlPicaVulkanDrawPlan& draw) {
    const auto& id = draw.Composition.TemporalIdentity;
    const auto& fb = draw.State.Framebuffer;
    return {id.Owner, id.Instance, id.Part, id.Slot, id.Lifetime,
            uint64_t(fb.ColorPhysicalAddress), uint64_t(fb.DepthPhysicalAddress),
            uint64_t(fb.Width), uint64_t(fb.Height), uint64_t(fb.ColorFormat), uint64_t(fb.DepthFormat),
            uint64_t(uint16_t(draw.State.Viewport.CornerX)), uint64_t(uint16_t(draw.State.Viewport.CornerY))};
}

// Runs of equal native key in a sorted instance list.
template <typename Visit>
void ForEachVisualNativeRun(const std::vector<VisualNativeDraw>& draws, Visit visit) {
    for (size_t begin = 0; begin < draws.size();) {
        size_t end = begin + 1U;
        while (end < draws.size() && draws[end].Key == draws[begin].Key) ++end;
        visit(begin, end);
        begin = end;
    }
}

void BuildVisualDrawMatching(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    VisualDrawMatching& matching,
    VisualMatchingScratch& scratch,
    VisualPreparedViews* preparedViews = nullptr,
    PlaceMoveHistoryState* moveState = nullptr) {
    VisualPreparedViews localViews;
    VisualPreparedViews* const activeViews =
        preparedViews != nullptr ? preparedViews : &localViews;
    PlaceMoveHistoryState* const activeMoveState =
        moveState != nullptr ? moveState : &gPlaceMoveState;
    activeMoveState->Building.Delta.assign(current.Draws.size(), {});
    activeMoveState->Building.Known.assign(current.Draws.size(), 0U);
    activeMoveState->Building.Sequence = current.Sequence;
    activeMoveState->Building.HasEntries = false;
    activeMoveState->BuildingPrepared = true;
    matching.PreviousByCurrent.assign(current.Draws.size(), std::nullopt);
    matching.StrictUniqueMatches = 0;
    matching.StrictOrdinalMatches = 0;
    matching.StructuralOrdinalMatches = 0;
    matching.PipelineOrdinalMatches = 0;
    matching.AmbiguousPrevious = 0;
    matching.AmbiguousCurrent = 0;
    matching.UnmatchedPrevious = 0;
    matching.UnmatchedCurrent = 0;
    scratch.PreviousMatched.assign(previous.Draws.size(), 0U);
    scratch.CurrentMatched.assign(current.Draws.size(), 0U);
    // Native instance matches are independent of draw order and cardinality.
    // Reserve every evidenced draw from the legacy interpolation matcher,
    // including unmatched/ambiguous ones, so it cannot pair their uniforms by
    // occurrence. Unknown producers retain their existing visual sampling,
    // but cannot acquire exact renderer motion history.
    auto& oldInstances = scratch.OldInstances;
    auto& newInstances = scratch.NewInstances;
    oldInstances.clear();
    newInstances.clear();
    for (size_t i = 0; i < previous.Draws.size(); ++i)
        if (previous.Draws[i].Composition.TemporalIdentity.Available()) {
            oldInstances.push_back({MakeVisualNativeKey(previous.Draws[i]), static_cast<uint32_t>(i)});
            scratch.PreviousMatched[i] = 1U;
        }
    for (size_t i = 0; i < current.Draws.size(); ++i)
        if (current.Draws[i].Composition.TemporalIdentity.Available()) {
            newInstances.push_back({MakeVisualNativeKey(current.Draws[i]), static_cast<uint32_t>(i)});
            scratch.CurrentMatched[i] = 1U;
        }
    std::sort(oldInstances.begin(), oldInstances.end());
    std::sort(newInstances.begin(), newInstances.end());
    ForEachVisualNativeRun(oldInstances, [&](size_t begin, size_t end) {
        if (end - begin != 1U) matching.AmbiguousPrevious += end - begin;
    });
    size_t old = 0;
    ForEachVisualNativeRun(newInstances, [&](size_t begin, size_t end) {
        if (end - begin != 1U) matching.AmbiguousCurrent += end - begin;
        const auto& key = newInstances[begin].Key;
        while (old < oldInstances.size() && oldInstances[old].Key < key) ++old;
        if (end - begin != 1U || old == oldInstances.size() || oldInstances[old].Key != key) return;
        const bool oldUnique = old + 1U == oldInstances.size() || oldInstances[old + 1U].Key != key;
        const size_t previousIndex = oldInstances[old].Index;
        const size_t currentIndex = newInstances[begin].Index;
        if (oldUnique && HaveMatchingPipelineLayout(previous.Draws[previousIndex], current.Draws[currentIndex])) {
            matching.PreviousByCurrent[currentIndex] =
                VisualDrawMatch{previousIndex, VisualDrawMatchKind::StrictUnique, true, true};
            ++matching.StrictUniqueMatches;
        }
    });
    static const std::vector<uint64_t> none;
    const auto hasUnmatched = [](const std::vector<uint8_t>& matched) {
        return !matched.empty() && std::memchr(matched.data(), 0, matched.size()) != nullptr;
    };
    if (hasUnmatched(scratch.PreviousMatched) && hasUnmatched(scratch.CurrentMatched)) {
        const auto previousStrict = ResolveVisualIdentities(previous.StrictDrawIdentities, previous.Draws,
                                                            ComputeSm3dlPicaVisualDrawIdentity, scratch.PreviousStrict);
        const auto currentStrict = ResolveVisualIdentities(current.StrictDrawIdentities, current.Draws,
                                                           ComputeSm3dlPicaVisualDrawIdentity, scratch.CurrentStrict);
        MatchEqualCardinalityGroups(
            previous, current, nullptr, scratch,
            matching.PreviousByCurrent, previousStrict, currentStrict,
            VisualDrawMatchKind::StrictUnique,
            VisualDrawMatchKind::StrictOrdinal, matching.StrictUniqueMatches,
            matching.StrictOrdinalMatches, &matching.AmbiguousPrevious,
            &matching.AmbiguousCurrent, activeViews, activeMoveState);
    }

    bool haveStructuralIdentities = false;
    if (hasUnmatched(scratch.PreviousMatched) && hasUnmatched(scratch.CurrentMatched)) {
        const auto previousStructural =
            ResolveVisualIdentities(none, previous.Draws, ComputeStructuralDrawIdentity, scratch.PreviousStructural);
        const auto currentStructural =
            ResolveVisualIdentities(none, current.Draws, ComputeStructuralDrawIdentity, scratch.CurrentStructural);
        haveStructuralIdentities = true;

        size_t unusedStructuralUniqueMatches = 0;
        MatchEqualCardinalityGroups(
            previous, current, nullptr, scratch,
            matching.PreviousByCurrent, previousStructural, currentStructural,
            VisualDrawMatchKind::StructuralOrdinal,
            VisualDrawMatchKind::StructuralOrdinal,
            unusedStructuralUniqueMatches, matching.StructuralOrdinalMatches,
            nullptr, nullptr);
        matching.StructuralOrdinalMatches += unusedStructuralUniqueMatches;

        if (hasUnmatched(scratch.PreviousMatched) && hasUnmatched(scratch.CurrentMatched)) {
            MatchMonotonicGroups(
                previous, current, scratch, matching.PreviousByCurrent,
                previousStructural, currentStructural,
                HaveMatchingStructuralLayout,
                VisualDrawMatchKind::StructuralOrdinal,
                matching.StructuralOrdinalMatches);
        }
    }

    // Promote unique flat-layer dynamic-VBO draws (such as ring-buffered
    // WipeRing / iris wipes whose DataOffset, VertexOffset, or
    // PhysicalBaseAddress rotates every frame) out of PipelineOrdinal into
    // unique StructuralOrdinal matches so FlatPerVertexPositionOnly and
    // FlatPositionRows run at 60 Hz.
    if (hasUnmatched(scratch.PreviousMatched) && hasUnmatched(scratch.CurrentMatched)) {
        bool anyUnmatchedPrevFlat = false;
        for (size_t i = 0; i < previous.Draws.size(); ++i) {
            if (scratch.PreviousMatched[i] == 0U && FlatLayerDraw(previous.Draws[i])) {
                anyUnmatchedPrevFlat = true;
                break;
            }
        }
        bool anyUnmatchedCurrFlat = false;
        if (anyUnmatchedPrevFlat) {
            for (size_t i = 0; i < current.Draws.size(); ++i) {
                if (scratch.CurrentMatched[i] == 0U && FlatLayerDraw(current.Draws[i])) {
                    anyUnmatchedCurrFlat = true;
                    break;
                }
            }
        }
        if (anyUnmatchedPrevFlat && anyUnmatchedCurrFlat) {
            auto& prevKeys = scratch.PreviousKeys;
            auto& currKeys = scratch.CurrentKeys;
            prevKeys.clear();
            currKeys.clear();
            for (size_t i = 0; i < previous.Draws.size(); ++i) {
                if (scratch.PreviousMatched[i] == 0U && FlatLayerDraw(previous.Draws[i])) {
                    prevKeys.push_back(
                        {ComputeDynamicFlatDrawIdentity(previous.Draws[i]), static_cast<uint32_t>(i)});
                }
            }
            for (size_t i = 0; i < current.Draws.size(); ++i) {
                if (scratch.CurrentMatched[i] == 0U && FlatLayerDraw(current.Draws[i])) {
                    currKeys.push_back(
                        {ComputeDynamicFlatDrawIdentity(current.Draws[i]), static_cast<uint32_t>(i)});
                }
            }
            std::sort(prevKeys.begin(), prevKeys.end());
            std::sort(currKeys.begin(), currKeys.end());
            ForEachCommonVisualGroup(
                prevKeys, currKeys,
                [&](std::span<const VisualKeyedDraw> prevGroup,
                    std::span<const VisualKeyedDraw> currGroup) {
                    if (prevGroup.empty() || prevGroup.size() != currGroup.size()) return;
                    const size_t n = prevGroup.size();
                    const bool unique = (n == 1U);
                    for (size_t k = 0; k < n; ++k) {
                        const size_t prevIdx = prevGroup[k].second;
                        const size_t currIdx = currGroup[k].second;
                        if (scratch.PreviousMatched[prevIdx] != 0U ||
                            scratch.CurrentMatched[currIdx] != 0U) {
                            return;
                        }
                        const auto& prevDraw = previous.Draws[prevIdx];
                        const auto& currDraw = current.Draws[currIdx];
                        if (!HaveMatchingDynamicFlatLayout(prevDraw, currDraw)) return;
                        const VisualDrawMatch candidate{
                            prevIdx, VisualDrawMatchKind::StructuralOrdinal, unique, true};
                        if (!IsDynamicFlatWipePair(prevDraw, currDraw, candidate) &&
                            !IsDynamicFlatUiPair(prevDraw, currDraw, candidate)) {
                            return;
                        }
                    }
                    for (size_t k = 0; k < n; ++k) {
                        const size_t prevIdx = prevGroup[k].second;
                        const size_t currIdx = currGroup[k].second;
                        matching.PreviousByCurrent[currIdx] = {
                            prevIdx, VisualDrawMatchKind::StructuralOrdinal, unique, true};
                        scratch.PreviousMatched[prevIdx] = 1U;
                        scratch.CurrentMatched[currIdx] = 1U;
                        ++matching.StructuralOrdinalMatches;
                    }
                });
        }
    }

    if (hasUnmatched(scratch.PreviousMatched) && hasUnmatched(scratch.CurrentMatched)) {
        const auto previousPipeline =
            ResolveVisualIdentities(none, previous.Draws, ComputePipelineDrawIdentity, scratch.PreviousPipeline);
        const auto currentPipeline =
            ResolveVisualIdentities(none, current.Draws, ComputePipelineDrawIdentity, scratch.CurrentPipeline);
        MatchMonotonicGroups(
            previous, current, scratch, matching.PreviousByCurrent,
            previousPipeline, currentPipeline,
            HaveMatchingPipelineLayout, VisualDrawMatchKind::PipelineOrdinal,
            matching.PipelineOrdinalMatches);
    }

    if (PlaceFinalPairingEnabled()) {
        // Each draw still without a partner takes the free draw of the step
        // before with the same structure (model part, vertex count, index
        // buffer, textures) whose vertex uniforms are closest, when that is
        // close (kFinalPairMaxDelta) and clearly closer than the second
        // closest (kFinalPairRatio), so look-alike copies are not swapped.
        // Free and unpaired are read from the pairs themselves: the tiers
        // above also settle draws they leave unpaired (a draw with the game's
        // own identity, a group paired by place). The jump rule still keeps
        // a pair from blending across a jump.
        constexpr double kFinalPairMaxDelta = 0.2;
        constexpr double kFinalPairRatio = 0.5;
        static thread_local std::vector<uint8_t> previousTaken;
        previousTaken.assign(previous.Draws.size(), 0U);
        size_t unpaired = 0;
        for (const auto& match : matching.PreviousByCurrent) {
            if (match.has_value()) previousTaken[match->PreviousIndex] = 1U;
            else ++unpaired;
        }
        if (unpaired != 0U && std::find(previousTaken.begin(), previousTaken.end(), 0U) != previousTaken.end()) {
            struct Keyed {
                uint64_t Key;
                uint32_t Index;
                bool operator<(const Keyed& other) const noexcept {
                    return Key != other.Key ? Key < other.Key : Index < other.Index;
                }
            };
            static thread_local std::vector<Keyed> freePrevious, openCurrent;
            freePrevious.clear();
            openCurrent.clear();
            for (size_t p = 0; p < previous.Draws.size(); ++p)
                if (previousTaken[p] == 0U)
                    freePrevious.push_back(
                        {(haveStructuralIdentities && scratch.PreviousStructural.Ready[p] != 0U)
                             ? scratch.PreviousStructural.Values[p]
                             : ComputeStructuralDrawIdentity(previous.Draws[p]),
                         static_cast<uint32_t>(p)});
            for (size_t c = 0; c < current.Draws.size(); ++c)
                if (!matching.PreviousByCurrent[c].has_value())
                    openCurrent.push_back(
                        {(haveStructuralIdentities && scratch.CurrentStructural.Ready[c] != 0U)
                             ? scratch.CurrentStructural.Values[c]
                             : ComputeStructuralDrawIdentity(current.Draws[c]),
                         static_cast<uint32_t>(c)});
            std::sort(freePrevious.begin(), freePrevious.end());
            struct FinalPair {
                double Delta;
                uint32_t Current;
                uint32_t Previous;
                bool Promote;
                bool HasMoveDelta;
                std::array<float, 3> MoveDelta;
            };
            static thread_local std::vector<FinalPair> finalPairs;
            static thread_local std::vector<double> prevBestDelta;
            static thread_local std::vector<double> prevSecondDelta;
            finalPairs.clear();
            const bool havePlaceViews =
                gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) &&
                activeViews->ResolvePlace(previous, current);
            const bool hasPrevMoveHistory =
                activeMoveState->History.Sequence == previous.Sequence;
            for (const auto& open : openCurrent) {
                const auto& currentDraw = current.Draws[open.Index];
                if (StencilDraw(currentDraw) && scratch.CurrentMatched[open.Index] != 0U) continue;
                const auto first = std::lower_bound(freePrevious.begin(), freePrevious.end(), Keyed{open.Key, 0U});
                auto last = first;
                while (last != freePrevious.end() && last->Key == open.Key) ++last;
                if (first == last || static_cast<size_t>(last - first) > kPlacePairingMaxGroup) continue;
                double best = std::numeric_limits<double>::infinity();
                double second = best;
                uint32_t bestPrevious = 0;
                for (auto it = first; it != last; ++it) {
                    const auto& previousDraw = previous.Draws[it->Index];
                    if (StencilDraw(previousDraw) && scratch.PreviousMatched[it->Index] != 0U) continue;
                    if (!HaveMatchingStructuralLayout(previousDraw, currentDraw)) continue;
                    const double delta = NormalizedVertexUniformDelta(previousDraw, currentDraw);
                    if (delta < best) {
                        second = best;
                        best = delta;
                        bestPrevious = it->Index;
                    } else if (delta < second) {
                        second = delta;
                    }
                }
                if (best <= kFinalPairMaxDelta && (!std::isfinite(second) || best <= kFinalPairRatio * second)) {
                    bool promote = false;
                    bool hasMoveDelta = false;
                    std::array<float, 3> moveDelta{};
                    const auto& prevBest = previous.Draws[bestPrevious];
                    if (havePlaceViews && currentDraw.VertexShader.TemporalProgram &&
                        currentDraw.VertexShader.TemporalProgram->UsesWorldProjectionRows) {
                        const PlaceMove move = MeasurePairMove(prevBest, currentDraw, activeViews->PreviousPlace,
                                                               activeViews->CurrentPlace);
                        if (move.Known) {
                            const float maxDist = StencilDraw(currentDraw) ? 55.0F : 60.0F;
                            bool velocityBounded = false;
                            if (hasPrevMoveHistory &&
                                bestPrevious < activeMoveState->History.Known.size() &&
                                activeMoveState->History.Known[bestPrevious] == 1U &&
                                move.TranslationDistance <= kPlaceMaxThreshold) {
                                const auto& vPrev = activeMoveState->History.Delta[bestPrevious];
                                const float vPrevSq =
                                    vPrev[0] * vPrev[0] + vPrev[1] * vPrev[1] + vPrev[2] * vPrev[2];
                                if (vPrevSq >= 20.0F * 20.0F) {
                                    const float dotProd =
                                        move.Delta[0] * vPrev[0] + move.Delta[1] * vPrev[1] +
                                        move.Delta[2] * vPrev[2];
                                    if (dotProd > 0.0F) {
                                        const float ex = move.Delta[0] - vPrev[0];
                                        const float ey = move.Delta[1] - vPrev[1];
                                        const float ez = move.Delta[2] - vPrev[2];
                                        velocityBounded =
                                            (ex * ex + ey * ey + ez * ez) <= 40.0F * 40.0F;
                                    }
                                }
                            }
                            const bool bounded =
                                (move.TranslationDistance <= maxDist || velocityBounded) &&
                                move.ScaleCost <= 45.0F;
                            // If PairGroupByPlace already examined and rejected this draw,
                            // refuse to cross-pair distant objects at large coordinates.
                            if (!bounded && scratch.CurrentMatched[open.Index] != 0U) {
                                continue;
                            }
                            if (bounded && !RecordArrayDraw(currentDraw) &&
                                (SameTextureAddresses(prevBest, currentDraw) ||
                                 IsStaticMeshTextureSwapPair(prevBest, currentDraw,
                                                             VisualDrawMatchKind::StructuralOrdinal))) {
                                promote = true;
                            }
                            hasMoveDelta = true;
                            moveDelta = move.Delta;
                        }
                    }
                    finalPairs.push_back({best, open.Index, bestPrevious, promote, hasMoveDelta, moveDelta});
                }
            }
            constexpr double kNoPrevDelta = 1.0e30;
            if (!finalPairs.empty()) {
                prevBestDelta.assign(previous.Draws.size(), kNoPrevDelta);
                prevSecondDelta.assign(previous.Draws.size(), kNoPrevDelta);
                for (const auto& pair : finalPairs) {
                    if (pair.Delta < prevBestDelta[pair.Previous]) {
                        prevSecondDelta[pair.Previous] = prevBestDelta[pair.Previous];
                        prevBestDelta[pair.Previous] = pair.Delta;
                    } else if (pair.Delta < prevSecondDelta[pair.Previous]) {
                        prevSecondDelta[pair.Previous] = pair.Delta;
                    }
                }
            }
            std::sort(finalPairs.begin(), finalPairs.end(), [](const FinalPair& a, const FinalPair& b) {
                if (a.Delta != b.Delta) return a.Delta < b.Delta;
                return a.Current < b.Current;
            });
            for (const auto& pair : finalPairs) {
                if (previousTaken[pair.Previous] != 0U || matching.PreviousByCurrent[pair.Current].has_value()) continue;
                const bool reverseUnique =
                    pair.Delta <= prevBestDelta[pair.Previous] &&
                    (prevSecondDelta[pair.Previous] >= kNoPrevDelta * 0.5 ||
                     pair.Delta <= kFinalPairRatio * prevSecondDelta[pair.Previous]);
                const bool canPromote = pair.Promote && reverseUnique;
                const auto matchKind =
                    canPromote ? VisualDrawMatchKind::StrictOrdinal : VisualDrawMatchKind::StructuralOrdinal;
                matching.PreviousByCurrent[pair.Current] = VisualDrawMatch{pair.Previous, matchKind, false, false};
                previousTaken[pair.Previous] = 1U;
                if (pair.HasMoveDelta &&
                    pair.Current < activeMoveState->Building.Delta.size() &&
                    activeMoveState->Building.Known[pair.Current] != 1U) {
                    const float distSq =
                        pair.MoveDelta[0] * pair.MoveDelta[0] +
                        pair.MoveDelta[1] * pair.MoveDelta[1] +
                        pair.MoveDelta[2] * pair.MoveDelta[2];
                    if (distSq >= 15.0F * 15.0F) {
                        activeMoveState->Building.Delta[pair.Current] = pair.MoveDelta;
                        activeMoveState->Building.Known[pair.Current] = 1U;
                        activeMoveState->Building.HasEntries = true;
                    }
                }
                if (canPromote) {
                    ++matching.StrictOrdinalMatches;
                } else {
                    ++matching.StructuralOrdinalMatches;
                }
            }
        }
    }

    if (const uint32_t off = InterpDisableMask(); (off & 0x700U) != 0U) {
        for (auto& match : matching.PreviousByCurrent) {
            if (!match.has_value()) continue;
            const bool drop = (match->Kind == VisualDrawMatchKind::PipelineOrdinal && (off & 0x100U)) ||
                              (match->Kind == VisualDrawMatchKind::StructuralOrdinal && (off & 0x200U)) ||
                              (match->Kind == VisualDrawMatchKind::StrictOrdinal && (off & 0x400U));
            if (drop) match.reset();
        }
    }
    // Keep complementary front/back stencil shadow-volume write pairs strictly
    // coupled: if the two passes diverge in match presence, previous partner
    // transform, or match strength, one pass blends while the other snaps or
    // drifts, leaving an uncancelled stencil ribbon across the screen.
    {
        static thread_local std::vector<size_t> stencilWrites;
        static thread_local std::vector<uint8_t> stencilPaired;
        stencilWrites.clear();
        for (size_t c = 0U; c < current.Draws.size(); ++c) {
            if (IsStencilShadowVolumeWriteDraw(current.Draws[c])) {
                stencilWrites.push_back(c);
            }
        }
        if (stencilWrites.size() >= 2U) {
            stencilPaired.assign(stencilWrites.size(), 0U);
            const auto adjustCount = [&](VisualDrawMatchKind kind, int delta) noexcept {
                size_t* counter = nullptr;
                switch (kind) {
                    case VisualDrawMatchKind::StrictUnique: counter = &matching.StrictUniqueMatches; break;
                    case VisualDrawMatchKind::StrictOrdinal: counter = &matching.StrictOrdinalMatches; break;
                    case VisualDrawMatchKind::StructuralOrdinal: counter = &matching.StructuralOrdinalMatches; break;
                    case VisualDrawMatchKind::PipelineOrdinal: counter = &matching.PipelineOrdinalMatches; break;
                }
                if (counter == nullptr) return;
                if (delta < 0) {
                    if (*counter > 0U) --(*counter);
                } else if (delta > 0) {
                    ++(*counter);
                }
            };
            const auto kindRank = [](VisualDrawMatchKind kind) noexcept -> int {
                switch (kind) {
                    case VisualDrawMatchKind::PipelineOrdinal: return 0;
                    case VisualDrawMatchKind::StructuralOrdinal: return 1;
                    case VisualDrawMatchKind::StrictOrdinal: return 2;
                    case VisualDrawMatchKind::StrictUnique: return 3;
                }
                return 0;
            };
            const auto resetMatch = [&](size_t idx) noexcept {
                auto& slot = matching.PreviousByCurrent[idx];
                if (slot.has_value()) {
                    adjustCount(slot->Kind, -1);
                    slot.reset();
                }
                if (idx < activeMoveState->Building.Known.size()) {
                    activeMoveState->Building.Known[idx] = 0U;
                }
            };
            const auto setMatchKind = [&](size_t idx, VisualDrawMatchKind newKind) noexcept {
                auto& slot = matching.PreviousByCurrent[idx];
                if (slot.has_value() && slot->Kind != newKind) {
                    adjustCount(slot->Kind, -1);
                    slot->Kind = newKind;
                    adjustCount(newKind, 1);
                }
            };
            for (size_t i = 0U; i < stencilWrites.size(); ++i) {
                if (stencilPaired[i] != 0U) continue;
                const size_t a = stencilWrites[i];
                size_t partnerPos = stencilWrites.size();
                for (size_t j = i + 1U; j < stencilWrites.size(); ++j) {
                    if (stencilPaired[j] != 0U) continue;
                    if (AreCoupledStencilVolumePair(current.Draws[a], current.Draws[stencilWrites[j]])) {
                        partnerPos = j;
                        break;
                    }
                }
                if (partnerPos == stencilWrites.size()) continue;
                stencilPaired[i] = 1U;
                stencilPaired[partnerPos] = 1U;
                const size_t b = stencilWrites[partnerPos];
                auto& ma = matching.PreviousByCurrent[a];
                auto& mb = matching.PreviousByCurrent[b];
                if (!ma.has_value() && !mb.has_value()) {
                    continue;
                }
                if (!ma.has_value() || !mb.has_value() ||
                    !AreCoupledStencilVolumePair(previous.Draws[ma->PreviousIndex],
                                                 previous.Draws[mb->PreviousIndex])) {
                    resetMatch(a);
                    resetMatch(b);
                    continue;
                }
                VisualDrawMatchKind unified =
                    kindRank(ma->Kind) <= kindRank(mb->Kind) ? ma->Kind : mb->Kind;
                if (unified == VisualDrawMatchKind::StructuralOrdinal &&
                    SameTextureAddresses(previous.Draws[ma->PreviousIndex], current.Draws[a]) !=
                        SameTextureAddresses(previous.Draws[mb->PreviousIndex], current.Draws[b])) {
                    unified = VisualDrawMatchKind::PipelineOrdinal;
                }
                setMatchKind(a, unified);
                setMatchKind(b, unified);
                const bool eqCard = ma->EqualCardinality && mb->EqualCardinality;
                ma->EqualCardinality = eqCard;
                mb->EqualCardinality = eqCard;
                if (a < activeMoveState->Building.Known.size() && b < activeMoveState->Building.Known.size()) {
                    if (activeMoveState->Building.Known[a] != activeMoveState->Building.Known[b]) {
                        activeMoveState->Building.Known[a] = 0U;
                        activeMoveState->Building.Known[b] = 0U;
                    }
                }
            }
        }
    }
    ReportMonotonicAlignment();
    const auto actualMatches = static_cast<size_t>(std::count_if(
        matching.PreviousByCurrent.begin(), matching.PreviousByCurrent.end(),
        [](const auto& match) { return match.has_value(); }));
    matching.UnmatchedPrevious = previous.Draws.size() - actualMatches;
    matching.UnmatchedCurrent = current.Draws.size() - actualMatches;
}

bool AreCoupledStencilVolumePair(const Sm3dlPicaVulkanDrawPlan& a,
                                 const Sm3dlPicaVulkanDrawPlan& b) {
    if (!IsStencilShadowVolumeWriteDraw(a) || !IsStencilShadowVolumeWriteDraw(b)) {
        return false;
    }
    const auto& sa = a.State.OutputMerger.Stencil;
    const auto& sb = b.State.OutputMerger.Stencil;
    const bool complementary =
        a.State.CullMode != b.State.CullMode ||
        sa.Pass != sb.Pass ||
        sa.DepthFail != sb.DepthFail;
    if (!complementary) {
        return false;
    }
    if (a.State.Framebuffer.ColorPhysicalAddress != b.State.Framebuffer.ColorPhysicalAddress ||
        a.State.Framebuffer.DepthPhysicalAddress != b.State.Framebuffer.DepthPhysicalAddress ||
        a.VertexShader.StateKey != b.VertexShader.StateKey ||
        a.VertexCount != b.VertexCount ||
        a.BaseVertex != b.BaseVertex ||
        a.Indexed != b.Indexed ||
        (a.Indexed && !EqualIndexBytes(a, b)) ||
        a.VertexBindings.size() != b.VertexBindings.size() ||
        a.VertexShader.Uniforms.BooleanMask != b.VertexShader.Uniforms.BooleanMask) {
        return false;
    }
    for (size_t i = 0U; i < a.VertexBindings.size(); ++i) {
        if (a.VertexBindings[i].Binding != b.VertexBindings[i].Binding ||
            a.VertexBindings[i].SourcePhysicalAddress != b.VertexBindings[i].SourcePhysicalAddress ||
            a.VertexBindings[i].ByteStride != b.VertexBindings[i].ByteStride) {
            return false;
        }
    }
    const auto& fa = a.VertexShader.Uniforms.Floats;
    const auto& fb = b.VertexShader.Uniforms.Floats;
    const DrawUniformReads reads = UniformReadsByDraw(a);
    const std::array<uint64_t, 2> activeMask{
        reads.Direct[0] | reads.Indexed[0],
        reads.Direct[1] | reads.Indexed[1],
    };
    if ((activeMask[0] | activeMask[1]) == 0ULL) {
        return std::memcmp(fa.data(), fb.data(), sizeof(fa)) == 0;
    }
    for (size_t w = 0U; w < 2U; ++w) {
        uint64_t bits = activeMask[w];
        while (bits != 0ULL) {
            const size_t bit = static_cast<size_t>(std::countr_zero(bits));
            bits &= (bits - 1ULL);
            const size_t row = w * 64U + bit;
            if (row < fa.size() && std::memcmp(fa[row].data(), fb[row].data(), sizeof(fa[row])) != 0) {
                return false;
            }
        }
    }
    return true;
}

VisualDrawMatching BuildVisualDrawMatching(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current) {
    VisualDrawMatching matching;
    VisualMatchingScratch scratch;
    BuildVisualDrawMatching(previous, current, matching, scratch);
    return matching;
}

Sm3dlPicaVisualTransitionStats
AnalyzeVisualTransitionWithMatching(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                    const VisualDrawMatching& matching,
                                    std::vector<VisualDrawDeltaFlags>* drawDeltas = nullptr,
                                    std::vector<double>* topTargetScratch = nullptr,
                                    VisualPreparedViews* preparedViews = nullptr,
                                    PlaceMoveHistoryState* moveState = nullptr) {
    Sm3dlPicaVisualTransitionStats stats;
    stats.PreviousDraws = previous.Draws.size();
    stats.CurrentDraws = current.Draws.size();
    stats.StrictUniqueMatchedDraws = matching.StrictUniqueMatches;
    stats.StrictOrdinalMatchedDraws = matching.StrictOrdinalMatches;
    stats.StructuralOrdinalMatchedDraws = matching.StructuralOrdinalMatches;
    stats.PipelineOrdinalMatchedDraws = matching.PipelineOrdinalMatches;
    stats.MatchedDraws = stats.StrictUniqueMatchedDraws + stats.StrictOrdinalMatchedDraws +
                         stats.StructuralOrdinalMatchedDraws + stats.PipelineOrdinalMatchedDraws;
    stats.AmbiguousPreviousDraws = matching.AmbiguousPrevious;
    stats.AmbiguousCurrentDraws = matching.AmbiguousCurrent;
    stats.UnmatchedPreviousDraws = matching.UnmatchedPrevious;
    stats.UnmatchedCurrentDraws = matching.UnmatchedCurrent;
    const size_t maximumDrawCount = std::max(stats.PreviousDraws, stats.CurrentDraws);
    if (maximumDrawCount != 0U) {
        stats.MatchedDrawCoverage = static_cast<double>(stats.MatchedDraws) / static_cast<double>(maximumDrawCount);
    }
    std::vector<double> localTopTargetDeltas;
    auto& topTargetDeltas = topTargetScratch != nullptr ? *topTargetScratch : localTopTargetDeltas;
    topTargetDeltas.clear();
    if (drawDeltas != nullptr) {
        drawDeltas->assign(current.Draws.size(), {});
    }
    struct CameraDeltaMemo {
        bool Valid = false;
        Fast::Renderer3ds::PicaVertexTransformLayout Layout{};
        std::array<std::array<float, 4>, 3> PrevView{}, PrevModel{}, CurView{}, CurModel{};
        std::array<std::array<float, 4>, 4> PrevProj{}, CurProj{};
        std::optional<Fast::Renderer3ds::PicaCameraTemporalDelta> Result;
    } cameraMemo;
    struct StaticViewCameraDeltaMemo {
        bool Valid = false;
        Fast::Renderer3ds::PicaVertexTransformLayout Layout{};
        std::array<std::array<float, 4>, 3> PrevView{}, CurView{};
        std::array<std::array<float, 4>, 4> PrevProj{}, CurProj{};
        std::optional<Fast::Renderer3ds::PicaCameraTemporalDelta> Result;
    } staticViewMemo;
    const auto isUniformScaledRigid3x4 = [](const std::array<float, 4>* rows) noexcept -> bool {
        double d00 = 0.0, d11 = 0.0, d22 = 0.0, d01 = 0.0, d02 = 0.0, d12 = 0.0;
        for (size_t r = 0; r < 3U; ++r) {
            for (size_t c = 0; c < 4U; ++c) {
                if (!std::isfinite(rows[r][c])) return false;
            }
        }
        for (size_t c = 0; c < 3U; ++c) {
            const double r0 = rows[0][c];
            const double r1 = rows[1][c];
            const double r2 = rows[2][c];
            d00 += r0 * r0;
            d11 += r1 * r1;
            d22 += r2 * r2;
            d01 += r0 * r1;
            d02 += r0 * r2;
            d12 += r1 * r2;
        }
        if (!(d00 > 1.0e-8)) return false;
        const double tol = 1.0e-4 * d00;
        return std::abs(d11 - d00) <= tol && std::abs(d22 - d00) <= tol &&
               std::abs(d01) <= tol && std::abs(d02) <= tol && std::abs(d12) <= tol;
    };

    // config/interp_place_jump: pairs whose place jumps (MeasurePairMove,
    // PlaceMoveHistory).
    const bool nw4cView = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    std::optional<PlaceView> previousPlaceView;
    std::optional<PlaceView> currentPlaceView;
    bool jumpRule = false;
    if (PlaceJumpRulesEnabled() && nw4cView) {
        VisualPreparedViews localViews;
        VisualPreparedViews& views = preparedViews != nullptr ? *preparedViews : localViews;
        if (views.ResolvePlace(previous, current)) {
            previousPlaceView = views.PreviousPlace;
            currentPlaceView = views.CurrentPlace;
            jumpRule = true;
        }
    }
    // The moves of the transition that ended in this one's older frame.
    PlaceMoveHistoryState* const activeMoveState =
        moveState != nullptr ? moveState : &gPlaceMoveState;
    PlaceMoveHistory& moveHistoryStore = activeMoveState->History;
    PlaceMoveHistory& moveBuildingStore = activeMoveState->Building;
    const bool moveHistory = jumpRule && moveHistoryStore.Sequence == previous.Sequence;
    if (!activeMoveState->BuildingPrepared ||
        moveBuildingStore.Delta.size() != current.Draws.size() ||
        moveBuildingStore.Known.size() != current.Draws.size()) {
        moveBuildingStore.Delta.assign(current.Draws.size(), {});
        moveBuildingStore.Known.assign(current.Draws.size(), 0U);
        moveBuildingStore.HasEntries = false;
    }
    activeMoveState->BuildingPrepared = false;

    const int policy = WeakPairPolicy();
    const uint32_t disableMask = InterpDisableMask();
    const bool checkQuiet = policy != 0 && jumpRule;
    const uint32_t topTargetAddress = current.TopTransfer.InputPhysicalAddress;

    struct ContinuousVertexUniformAnalysis {
        bool Differ = false;
        bool Quiet = true;
        bool ExactChangedRowMask = false;
        double MaxDelta = 0.0;
        uint32_t ChangedPageMask = 0x00FFFFFFU;
        std::array<uint64_t, 2> ChangedRowMask{{~0ULL, ~0ULL}};
    };
    const auto analyzeContinuousVertexUniforms =
        [nw4cView](const Sm3dlPicaVulkanDrawPlan& previousDraw,
                   const Sm3dlPicaVulkanDrawPlan& currentDraw,
                   bool needQuiet,
                   bool needDelta) noexcept -> ContinuousVertexUniformAnalysis {
        ContinuousVertexUniformAnalysis result;
        const auto& before = previousDraw.VertexShader.Uniforms.Floats;
        const auto& after = currentDraw.VertexShader.Uniforms.Floats;
        static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(before)>> == 96U);
        const uint32_t activePages = ActiveVertexFloatPageMask(previousDraw, currentDraw);
        if (!needDelta) {
            result.Differ = ContinuousVertexUniformValuesDiffer(previousDraw, currentDraw);
            if (result.Differ && needQuiet) {
                const size_t rows = std::min<size_t>({before.size(), after.size(), 0x56U});
                for (uint32_t pages = activePages & 0x003FFFFFU; pages != 0U;
                     pages &= pages - 1U) {
                    const size_t base = static_cast<size_t>(std::countr_zero(pages)) * 4U;
                    const size_t end = std::min<size_t>(base + 4U, rows);
                    for (size_t row = base; row < end; ++row) {
                        if (!(std::abs(before[row][3] - after[row][3]) < kPlaceQuietMove)) {
                            result.Quiet = false;
                            break;
                        }
                    }
                    if (!result.Quiet) {
                        break;
                    }
                }
            }
            return result;
        }
        result.ChangedPageMask = 0U;
        result.ChangedRowMask = {0ULL, 0ULL};
        const size_t limit = std::min(before.size(), nw4cView ? size_t{0x5DU} : size_t{0x5CU});
        const size_t quietEnd = needQuiet ? std::min<size_t>(limit, 0x56U) : 0U;
        uint64_t equalRowNonFinite = 0ULL;
        const auto accumulateRowNonFinite = [&equalRowNonFinite](const std::array<float, 4>& row) noexcept {
            uint64_t lo = 0, hi = 0;
            std::memcpy(&lo, row.data(), 8U);
            std::memcpy(&hi, row.data() + 2U, 8U);
            equalRowNonFinite |= ((lo & kFloatExpMask64) + kFloatExpAdd64) |
                                 ((hi & kFloatExpMask64) + kFloatExpAdd64);
        };
        const auto recordChangedRow = [&](size_t rowIdx) noexcept {
            result.ChangedPageMask |= (uint32_t{1U} << (rowIdx >> 2U));
            result.ChangedRowMask[rowIdx >> 6U] |= (uint64_t{1U} << (rowIdx & 63U));
        };
        const auto handleDifferingRow = [&](size_t rowIdx) noexcept {
            recordChangedRow(rowIdx);
            if (!result.Differ && before[rowIdx] != after[rowIdx]) {
                result.Differ = true;
            }
            if (rowIdx < quietEnd && result.Quiet &&
                !(std::abs(before[rowIdx][3] - after[rowIdx][3]) < kPlaceQuietMove)) {
                result.Quiet = false;
            }
            UpdateRowNormalizedDelta(before[rowIdx], after[rowIdx], result.MaxDelta);
        };
#if defined(__aarch64__) && defined(__ARM_NEON)
        const uint32x4_t expMask = vdupq_n_u32(0x7F800000U);
        const uint32x4_t expAdd = vdupq_n_u32(0x00800000U);
        uint32x4_t equalVecNonFinite = vdupq_n_u32(0U);
#elif defined(__SSE2__)
        const __m128i expMask = _mm_set1_epi32(0x7F800000);
        const __m128i expAdd = _mm_set1_epi32(0x00800000);
        __m128i equalVecNonFinite = _mm_setzero_si128();
#endif
        // Scan camera rows 0x56..0x5C (view rows 0x5A..0x5C first) before pages
        // 0..20 so result.Differ latches immediately on moving-camera frames
        // and equal pages skip redundant non-finite checks whenever Quiet is
        // not needed or already false.
        const auto checkCameraRow = [&](size_t rowIdx) noexcept {
            if ((activePages & (uint32_t{1U} << (rowIdx >> 2U))) == 0U) {
                return;
            }
            if (SameFloatRowBits(before[rowIdx], after[rowIdx])) {
                if (!result.Differ) {
                    accumulateRowNonFinite(after[rowIdx]);
                }
                return;
            }
            handleDifferingRow(rowIdx);
        };
        for (size_t tail = 0x5AU; tail < limit; ++tail) {
            checkCameraRow(tail);
        }
        if (nw4cView && 0x59U < limit) {
            checkCameraRow(0x59U);
        }
        checkCameraRow(0x58U);
        checkCameraRow(0x56U);
        checkCameraRow(0x57U);

        for (uint32_t pages = activePages & 0x001FFFFFU; pages != 0U;
             pages &= pages - 1U) {
            const uint32_t pageIdx = static_cast<uint32_t>(std::countr_zero(pages));
            const size_t index = static_cast<size_t>(pageIdx) * 4U;
            const uint32_t diffMask = DiffFloatRows4Mask(&before[index], &after[index]);
            if (diffMask == 0U) {
                if (!result.Differ || (result.Quiet && index < quietEnd)) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                    const auto* ap = reinterpret_cast<const uint32_t*>(&after[index]);
                    const uint32x4_t n0 = vaddq_u32(vandq_u32(vld1q_u32(ap), expMask), expAdd);
                    const uint32x4_t n1 = vaddq_u32(vandq_u32(vld1q_u32(ap + 4U), expMask), expAdd);
                    const uint32x4_t n2 = vaddq_u32(vandq_u32(vld1q_u32(ap + 8U), expMask), expAdd);
                    const uint32x4_t n3 = vaddq_u32(vandq_u32(vld1q_u32(ap + 12U), expMask), expAdd);
                    equalVecNonFinite = vorrq_u32(equalVecNonFinite,
                                                  vorrq_u32(vorrq_u32(n0, n1), vorrq_u32(n2, n3)));
#elif defined(__SSE2__)
                    const auto* ap = reinterpret_cast<const __m128i*>(&after[index]);
                    const __m128i n0 = _mm_add_epi32(_mm_and_si128(_mm_loadu_si128(ap), expMask), expAdd);
                    const __m128i n1 = _mm_add_epi32(_mm_and_si128(_mm_loadu_si128(ap + 1), expMask), expAdd);
                    const __m128i n2 = _mm_add_epi32(_mm_and_si128(_mm_loadu_si128(ap + 2), expMask), expAdd);
                    const __m128i n3 = _mm_add_epi32(_mm_and_si128(_mm_loadu_si128(ap + 3), expMask), expAdd);
                    equalVecNonFinite = _mm_or_si128(equalVecNonFinite,
                                                     _mm_or_si128(_mm_or_si128(n0, n1), _mm_or_si128(n2, n3)));
#else
                    for (size_t k = 0; k < 4U; ++k) {
                        accumulateRowNonFinite(after[index + k]);
                    }
#endif
                }
                continue;
            }
            result.ChangedPageMask |= (uint32_t{1U} << pageIdx);
            result.ChangedRowMask[index >> 6U] |= (static_cast<uint64_t>(diffMask) << (index & 63U));
            if (result.Differ && (!result.Quiet || index >= quietEnd)) {
                for (uint32_t m = diffMask; m != 0U; m &= m - 1U) {
                    const size_t k = static_cast<size_t>(std::countr_zero(m));
                    UpdateRowNormalizedDelta(before[index + k], after[index + k], result.MaxDelta);
                }
            } else {
                for (size_t k = 0; k < 4U; ++k) {
                    const size_t rowIdx = index + k;
                    if ((diffMask & (1U << k)) == 0U) {
                        if (!result.Differ || (result.Quiet && rowIdx < quietEnd)) {
                            accumulateRowNonFinite(after[rowIdx]);
                        }
                        continue;
                    }
                    handleDifferingRow(rowIdx);
                }
            }
        }
        if ((activePages & (uint32_t{1U} << 21U)) != 0U) {
            for (size_t rowIdx = 0x54U; rowIdx <= 0x55U; ++rowIdx) {
                if (SameFloatRowBits(before[rowIdx], after[rowIdx])) {
                    if (!result.Differ || (result.Quiet && rowIdx < quietEnd)) {
                        accumulateRowNonFinite(after[rowIdx]);
                    }
                    continue;
                }
                handleDifferingRow(rowIdx);
            }
        }
        bool anyEqualNonFinite = (equalRowNonFinite & kFloatSignBit64) != 0ULL;
#if defined(__aarch64__) && defined(__ARM_NEON)
        anyEqualNonFinite |= (vmaxvq_u32(vshrq_n_u32(equalVecNonFinite, 31)) != 0U);
#elif defined(__SSE2__)
        anyEqualNonFinite |= (_mm_movemask_ps(_mm_castsi128_ps(equalVecNonFinite)) != 0);
#endif
        if (anyEqualNonFinite) [[unlikely]] {
            result.ChangedPageMask = 0x00FFFFFFU;
            result.ChangedRowMask = {~0ULL, ~0ULL};
            if (!result.Differ) {
                result.Differ = ContinuousVertexUniformValuesDiffer(previousDraw, currentDraw);
            }
            if (needQuiet && result.Quiet) {
                const size_t rows = std::min<size_t>({before.size(), after.size(), 0x56U});
                for (size_t row = 0; row < rows; ++row) {
                    if (!(std::abs(before[row][3] - after[row][3]) < kPlaceQuietMove)) {
                        result.Quiet = false;
                        break;
                    }
                }
            }
        } else {
            result.ExactChangedRowMask = true;
        }
        return result;
    };

    VisualLightingDiffMemo lightingDiffMemo;
    for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
        if (!matching.PreviousByCurrent[currentIndex].has_value()) {
            continue;
        }
        const auto& previousDraw = previous.Draws[matching.PreviousByCurrent[currentIndex]->PreviousIndex];
        const auto& currentDraw = current.Draws[currentIndex];
        const bool isTopTarget =
            currentDraw.State.Framebuffer.ColorPhysicalAddress == topTargetAddress;
        VisualDrawDeltaFlags delta;
        const bool checkPerVertex =
            PerVertexBlendAllowed(currentDraw) &&
            previousDraw.BaseVertex == currentDraw.BaseVertex &&
            EqualIndexBytes(previousDraw, currentDraw);
        bool perInstanceCandidateDiff = false;
        bool perVertexCandidateDiff = false;
        for (size_t idx = 0; idx < currentDraw.VertexBindings.size(); ++idx) {
            const auto& right = currentDraw.VertexBindings[idx];
            if (right.InputRate == Sm3dlPicaVertexInputRate::PerInstance) {
                if (!perInstanceCandidateDiff) {
                    const auto* left =
                        FindVertexBindingHint(previousDraw, right.Binding, idx);
                    if (left != nullptr &&
                        left->InputRate == Sm3dlPicaVertexInputRate::PerInstance &&
                        left->ByteStride == right.ByteStride &&
                        !EqualBindingBytes(*left, right)) {
                        perInstanceCandidateDiff = true;
                    }
                }
            } else if (checkPerVertex && !perVertexCandidateDiff &&
                       right.InputRate == Sm3dlPicaVertexInputRate::PerVertex) {
                const auto* left =
                    FindVertexBindingHint(previousDraw, right.Binding, idx);
                if (left != nullptr &&
                    left->InputRate == Sm3dlPicaVertexInputRate::PerVertex &&
                    left->ByteStride == right.ByteStride &&
                    !EqualBindingBytes(*left, right)) {
                    perVertexCandidateDiff = true;
                }
            }
        }
        delta.PerInstanceVertex =
            perInstanceCandidateDiff &&
            InterpolatableVertexValuesDiffer(
                previousDraw, currentDraw, Sm3dlPicaVertexInputRate::PerInstance);
        delta.PerVertex =
            perVertexCandidateDiff &&
            InterpolatableVertexValuesDiffer(
                previousDraw, currentDraw, Sm3dlPicaVertexInputRate::PerVertex);
        const ContinuousVertexUniformAnalysis vertexUniformAnalysis =
            analyzeContinuousVertexUniforms(previousDraw, currentDraw, checkQuiet, isTopTarget);
        const bool continuousVertexUniformsDiffer = vertexUniformAnalysis.Differ;
        delta.VertexUniforms =
            VertexUniformBlendAllowed(currentDraw) && continuousVertexUniformsDiffer;
        delta.ChangedVertexFloatPageMask = vertexUniformAnalysis.ChangedPageMask;
        delta.ChangedVertexFloatRows = vertexUniformAnalysis.ChangedRowMask;
        delta.FragmentUniforms =
            ContinuousFragmentUniformValuesDiffer(previousDraw, currentDraw, &lightingDiffMemo);
        delta.Viewport =
            ContinuousViewportValuesDiffer(previousDraw, currentDraw);
        delta.BlendConstantColor =
            previousDraw.State.OutputMerger.Blend.ConstantColor !=
            currentDraw.State.OutputMerger.Blend.ConstantColor;
        delta.LightBinding =
            !(previousDraw.HasKnownDefaultLightBinding() &&
              currentDraw.HasKnownDefaultLightBinding()) &&
            (previousDraw.LightBinding != currentDraw.LightBinding);
        if (policy != 0) {
            const auto kind = matching.PreviousByCurrent[currentIndex]->Kind;
            bool jumps = false;
            PlaceMove measuredMove;
            bool measuredMoveAttempted = false;
            const std::array<uint64_t, 2>* precomputedMask =
                vertexUniformAnalysis.ExactChangedRowMask
                    ? &vertexUniformAnalysis.ChangedRowMask
                    : nullptr;
            const auto getMeasuredMove = [&]() -> const PlaceMove& {
                if (!measuredMoveAttempted) {
                    measuredMoveAttempted = true;
                    measuredMove = MeasurePairMove(previousDraw, currentDraw,
                                                   previousPlaceView, currentPlaceView,
                                                   precomputedMask);
                }
                return measuredMove;
            };
            if (jumpRule && continuousVertexUniformsDiffer && !vertexUniformAnalysis.Quiet) {
                const PlaceMove& move = getMeasuredMove();
                if (move.Known) {
                    moveBuildingStore.Delta[currentIndex] = move.Delta;
                    moveBuildingStore.Known[currentIndex] = 1U;
                    moveBuildingStore.HasEntries = true;
                    if (move.Cost > kPlaceMaxThreshold && moveHistory) {
                        const size_t previousIndex = matching.PreviousByCurrent[currentIndex]->PreviousIndex;
                        std::array<float, 3> before{};
                        if (previousIndex < moveHistoryStore.Known.size() &&
                            moveHistoryStore.Known[previousIndex] == 1U) {
                            before = moveHistoryStore.Delta[previousIndex];
                        }
                        float change = 0.0F;
                        for (size_t k = 0; k < 3U; ++k) change += (move.Delta[k] - before[k]) * (move.Delta[k] - before[k]);
                        jumps = change > kPlaceMaxThreshold * kPlaceMaxThreshold;
                    }
                    // Guard against simultaneous opposite texture swaps across
                    // identical stacked/adjacent actors (e.g. two Paragoombas
                    // swapping open/closed eye textures on the same step so a
                    // 1<->1 StrictUnique group cross-pairs across ~130 units):
                    // reject unconfirmed >95u StrictUnique jumps without
                    // collinear velocity.
                    const auto& strictMatch = *matching.PreviousByCurrent[currentIndex];
                    const bool hasEnabledTexture = std::any_of(
                        currentDraw.Textures.begin(), currentDraw.Textures.end(),
                        [](const auto& tex) noexcept { return tex.State.Enabled; });
                    if (!jumps && moveHistory && strictMatch.EqualCardinality &&
                        kind == VisualDrawMatchKind::StrictUnique && !StencilDraw(currentDraw) &&
                        hasEnabledTexture && move.TranslationDistance > 95.0F) {
                        const size_t prev = strictMatch.PreviousIndex;
                        bool along = false;
                        if (prev < moveHistoryStore.Known.size() &&
                            moveHistoryStore.Known[prev] == 1U) {
                            const auto& v = moveHistoryStore.Delta[prev];
                            float err = 0.0F;
                            for (size_t k = 0; k < 3U; ++k) {
                                err += (move.Delta[k] - v[k]) * (move.Delta[k] - v[k]);
                            }
                            along = err <= 40.0F * 40.0F;
                        }
                        jumps = !along;
                    }
                }
            } else if (!nw4cView && PlaceJumpRulesEnabled() && continuousVertexUniformsDiffer) {
                const size_t previousIndex = matching.PreviousByCurrent[currentIndex]->PreviousIndex;
                const bool prevHistOk = moveHistoryStore.Sequence == previous.Sequence &&
                                        previousIndex < moveHistoryStore.Known.size() &&
                                        moveHistoryStore.Known[previousIndex] == 1U;
                const std::array<float, 3> prevDelta =
                    prevHistOk ? moveHistoryStore.Delta[previousIndex] : std::array<float, 3>{};
                std::array<float, 3> curDelta{};
                bool curDeltaValid = false;
                if (NonNw4cDrawTransformJumps(previousDraw, currentDraw, prevHistOk, prevDelta,
                                              curDelta, curDeltaValid)) {
                    jumps = true;
                }
                if (curDeltaValid) {
                    moveBuildingStore.Delta[currentIndex] = curDelta;
                    moveBuildingStore.Known[currentIndex] = 1U;
                    moveBuildingStore.HasEntries = true;
                }
            }
            if (jumps) {
                ++gPlacePairingStats.Jumps;
#if !defined(__SWITCH__)
                // SM3DL_INTERP_JUMP_LOG=1 (desktop): each pair not blended across a jump.
                static const bool jumpLog = std::getenv("SM3DL_INTERP_JUMP_LOG") != nullptr;
                if (jumpLog) {
                    const auto& fa = previousDraw.VertexShader.Uniforms.Floats;
                    const auto& fb = currentDraw.VertexShader.Uniforms.Floats;
                    std::fprintf(stderr, "SM3DL_INTERP_JUMP steps=%llu-%llu draw=%zu vertices=%u kind=%d row=0x%zx cost=%.0f "
                                         "t=(%g %g %g)->(%g %g %g) l0=(%g %g %g)->(%g %g %g)\n",
                                 static_cast<unsigned long long>(previous.Sequence),
                                 static_cast<unsigned long long>(current.Sequence), currentIndex,
                                 static_cast<unsigned>(currentDraw.VertexCount), static_cast<int>(kind), gLastJumpRow,
                                 static_cast<double>(gLastJumpCost), double(fa[gLastJumpRow][3]),
                                 double(fa[gLastJumpRow + 1][3]), double(fa[gLastJumpRow + 2][3]),
                                 double(fb[gLastJumpRow][3]), double(fb[gLastJumpRow + 1][3]),
                                 double(fb[gLastJumpRow + 2][3]), double(fa[gLastJumpRow][0]), double(fa[gLastJumpRow][1]),
                                 double(fa[gLastJumpRow][2]), double(fb[gLastJumpRow][0]), double(fb[gLastJumpRow][1]),
                                 double(fb[gLastJumpRow][2]));
                }
#endif
            }
            const auto& currentMatch = *matching.PreviousByCurrent[currentIndex];
            bool textureSwapAllowed = IsStaticMeshTextureSwapPair(previousDraw, currentDraw, kind);
            if (textureSwapAllowed) {
                const PlaceMove& swapMove = getMeasuredMove();
                const float maxTrans =
                    IsSkeletalCharacterMesh(currentDraw)
                        ? kStaticMeshTextureSwapMaxSkeletalTranslation
                        : kStaticMeshTextureSwapMaxTranslation;
                if (swapMove.Known &&
                    (swapMove.TranslationDistance > maxTrans ||
                     swapMove.ScaleCost > kStaticMeshTextureSwapMaxScaleCost)) {
                    textureSwapAllowed = false;
                }
            }
            bool confidentStencil =
                StencilBlendEnabled() && StencilDraw(currentDraw) &&
                kind == VisualDrawMatchKind::StructuralOrdinal &&
                SameTextureAddresses(previousDraw, currentDraw);
            if (confidentStencil) {
                const PlaceMove& stencilMove = getMeasuredMove();
                if (!stencilMove.Known || stencilMove.TranslationDistance > 35.0F || stencilMove.ScaleCost > 12.0F) {
                    confidentStencil = false;
                }
            }
            bool stencilScaleSnap = false;
            if (StencilBlendEnabled() && StencilDraw(currentDraw) && StrictMatchKind(kind)) {
                const PlaceMove& stencilMove = getMeasuredMove();
                if (stencilMove.Known && stencilMove.ScaleCost > 12.0F) {
                    stencilScaleSnap = true;
                }
            }
            const bool dynamicFlatWipe = IsDynamicFlatWipePair(previousDraw, currentDraw, currentMatch);
            const bool dynamicFlatUi = IsDynamicFlatUiPair(previousDraw, currentDraw, currentMatch);
            const bool weakPair =
                (kind == VisualDrawMatchKind::StructuralOrdinal &&
                 !textureSwapAllowed && !confidentStencil && !dynamicFlatWipe && !dynamicFlatUi) ||
                kind == VisualDrawMatchKind::PipelineOrdinal || jumps;
            const bool weakParticles = WeakParticleDraw(previousDraw, currentDraw, kind);
            if (RecordArrayDraw(currentDraw)) CountParticlePair(!weakParticles);
            const bool weakStencil =
                stencilScaleSnap || (!confidentStencil && WeakStencilDraw(previousDraw, currentDraw, kind));
            const bool records = weakParticles || weakStencil;
            if (FlatLayerDraw(currentDraw) || weakPair || records) {
                const bool isFlat = FlatLayerDraw(currentDraw);
                const bool cameraRows = (weakPair || records) && policy == 1 && delta.VertexUniforms && !isFlat;
                const bool flatUnique = kind == VisualDrawMatchKind::StrictUnique || dynamicFlatWipe;
                const bool flatPerVertexAllowed = flatUnique || currentMatch.EqualCardinality;
                const bool flatStrict = isFlat && !weakPair && !records && FlatBlendEnabled();
                const bool flatPerVertex =
                    flatStrict && flatPerVertexAllowed && FlatPerVertexPositionOnly(previousDraw, currentDraw);
                bool flatColorPerInst = false;
                bool flatColorPerVert = false;
                const bool flatSameGeo = flatStrict && FlatSameGeometry(previousDraw, currentDraw);
                const bool flatColorOnly =
                    flatStrict && !flatPerVertex && !flatSameGeo &&
                    FlatColorOnlyVertexDiff(previousDraw, currentDraw, &flatColorPerInst, &flatColorPerVert);
                const bool flatCompat = flatPerVertex || flatSameGeo || flatColorOnly;
                std::array<uint64_t, 2> flatRows{};
                bool flatPositionRejected = false;
                const bool positionRows =
                    flatCompat && FlatPositionRows(previousDraw, currentDraw, flatRows, flatUnique, flatPerVertex,
                                                   &flatPositionRejected, currentMatch.EqualCardinality);
                const bool keepFrag = flatCompat && delta.FragmentUniforms && !flatPositionRejected;
                const bool keepBlend = flatCompat && delta.BlendConstantColor && !flatPositionRejected;
                // The same piece of the 2D layer, placed elsewhere by the
                // single-screen composer this step (its viewport moved or
                // changed size within CompatibleFlatWidePlacement): the
                // in-between frame places it part of the way, like its rows.
                const bool keepViewport = flatCompat && delta.Viewport && !flatPositionRejected;
                const bool keepPerInst = flatColorPerInst && delta.PerInstanceVertex && !flatPositionRejected;
                const bool keepPerVert =
                    (flatPerVertex || (flatColorPerVert && delta.PerVertex)) && !flatPositionRejected;
                delta = {};
                delta.VertexUniforms = cameraRows || positionRows;
                delta.VertexUniformsCameraOnly = cameraRows;
                delta.VertexUniformsPositionOnly = positionRows;
                delta.FragmentUniforms = keepFrag;
                delta.BlendConstantColor = keepBlend;
                delta.Viewport = keepViewport;
                delta.PerInstanceVertex = keepPerInst;
                delta.PerVertex = keepPerVert;
            }
        }
        if (disableMask != 0U) {
            if (disableMask & 0x01U) delta.VertexUniforms = false;
            if (disableMask & 0x02U) delta.FragmentUniforms = false;
            if (disableMask & 0x04U) delta.Viewport = false;
            if (disableMask & 0x08U) delta.BlendConstantColor = false;
            if (disableMask & 0x10U) delta.LightBinding = false;
            if (disableMask & 0x20U) delta.PerInstanceVertex = false;
        }
        delta.Continuous = delta.PerInstanceVertex || delta.PerVertex ||
                           delta.VertexUniforms || delta.FragmentUniforms ||
                           delta.Viewport || delta.BlendConstantColor || delta.LightBinding;
        if (delta.Continuous) {
            ++stats.ChangedContinuousDraws;
        }
        if (delta.PerInstanceVertex) {
            ++stats.ChangedPerInstanceVertexDraws;
        }
        if (delta.PerVertex) {
            ++stats.ChangedPerVertexDraws;
        }
        if (drawDeltas != nullptr) {
            (*drawDeltas)[currentIndex] = delta;
        }
        if (isTopTarget) {
            ++stats.TopTargetMatchedDraws;
            topTargetDeltas.push_back(
                continuousVertexUniformsDiffer
                    ? vertexUniformAnalysis.MaxDelta
                    : 0.0);
            const auto& currentProgram = currentDraw.VertexShader.TemporalProgram;
            const auto& previousProgram = previousDraw.VertexShader.TemporalProgram;
            const auto skinned = [](const auto& draw) {
                const auto& skeleton = draw.VertexShader.TemporalProgram->Hooks.Skeleton;
                return skeleton.Available() &&
                    (draw.VertexShader.Uniforms.BooleanMask & (1U << skeleton.EnableBooleanUniform)) != 0;
            };
            if (currentProgram && previousProgram && !skinned(currentDraw) && !skinned(previousDraw) &&
                currentDraw.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld &&
                previousDraw.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld &&
                currentProgram->Hooks.Transform == previousProgram->Hooks.Transform) {
                const auto& layout = currentProgram->Hooks.Transform;
                const auto& prevFloats = previousDraw.VertexShader.Uniforms.Floats;
                const auto& curFloats = currentDraw.VertexShader.Uniforms.Floats;
                std::optional<Fast::Renderer3ds::PicaCameraTemporalDelta> camera;
                const bool inBounds = layout.Available() &&
                                      layout.ViewFirstUniform + 3U <= prevFloats.size() &&
                                      layout.ModelFirstUniform + 3U <= prevFloats.size() &&
                                      layout.ProjectionFirstUniform + 4U <= prevFloats.size();
                const bool staticRigidModel =
                    inBounds &&
                    Sm3dlPicaBytesEqualFixed16<48U>(&prevFloats[layout.ModelFirstUniform],
                                                    &curFloats[layout.ModelFirstUniform]) &&
                    isUniformScaledRigid3x4(&prevFloats[layout.ModelFirstUniform]);
                if (staticRigidModel && staticViewMemo.Valid && staticViewMemo.Layout == layout &&
                    Sm3dlPicaBytesEqualFixed16<48U>(staticViewMemo.PrevView.data(), &prevFloats[layout.ViewFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<48U>(staticViewMemo.CurView.data(), &curFloats[layout.ViewFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<64U>(staticViewMemo.PrevProj.data(), &prevFloats[layout.ProjectionFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<64U>(staticViewMemo.CurProj.data(), &curFloats[layout.ProjectionFirstUniform])) {
                    camera = staticViewMemo.Result;
                } else if (inBounds && cameraMemo.Valid && cameraMemo.Layout == layout &&
                    Sm3dlPicaBytesEqualFixed16<48U>(cameraMemo.PrevView.data(), &prevFloats[layout.ViewFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<48U>(cameraMemo.PrevModel.data(), &prevFloats[layout.ModelFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<48U>(cameraMemo.CurView.data(), &curFloats[layout.ViewFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<48U>(cameraMemo.CurModel.data(), &curFloats[layout.ModelFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<64U>(cameraMemo.PrevProj.data(), &prevFloats[layout.ProjectionFirstUniform]) &&
                    Sm3dlPicaBytesEqualFixed16<64U>(cameraMemo.CurProj.data(), &curFloats[layout.ProjectionFirstUniform])) {
                    camera = cameraMemo.Result;
                } else {
                    camera = Fast::Renderer3ds::MeasurePicaRigidViewTemporalDelta(layout, prevFloats, curFloats);
                    if (staticRigidModel) {
                        staticViewMemo.Valid = true;
                        staticViewMemo.Layout = layout;
                        std::memcpy(staticViewMemo.PrevView.data(), &prevFloats[layout.ViewFirstUniform], 3U * 16U);
                        std::memcpy(staticViewMemo.CurView.data(), &curFloats[layout.ViewFirstUniform], 3U * 16U);
                        std::memcpy(staticViewMemo.PrevProj.data(), &prevFloats[layout.ProjectionFirstUniform], 4U * 16U);
                        std::memcpy(staticViewMemo.CurProj.data(), &curFloats[layout.ProjectionFirstUniform], 4U * 16U);
                        staticViewMemo.Result = camera;
                    }
                    if (inBounds) {
                        cameraMemo.Valid = true;
                        cameraMemo.Layout = layout;
                        std::memcpy(cameraMemo.PrevView.data(), &prevFloats[layout.ViewFirstUniform], 3U * 16U);
                        std::memcpy(cameraMemo.PrevModel.data(), &prevFloats[layout.ModelFirstUniform], 3U * 16U);
                        std::memcpy(cameraMemo.CurView.data(), &curFloats[layout.ViewFirstUniform], 3U * 16U);
                        std::memcpy(cameraMemo.CurModel.data(), &curFloats[layout.ModelFirstUniform], 3U * 16U);
                        std::memcpy(cameraMemo.PrevProj.data(), &prevFloats[layout.ProjectionFirstUniform], 4U * 16U);
                        std::memcpy(cameraMemo.CurProj.data(), &curFloats[layout.ProjectionFirstUniform], 4U * 16U);
                        cameraMemo.Result = camera;
                    }
                }
                if (camera) {
                    ++stats.CameraMatchedDraws;
                    if (camera->Discontinuous()) ++stats.CameraDiscontinuousDraws;
                }
            } else if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) &&
                       currentProgram && previousProgram &&
                       !skinned(currentDraw) && !skinned(previousDraw) &&
                       !currentProgram->UsesAddressRegister && !previousProgram->UsesAddressRegister &&
                       currentDraw.CompositionDomain != Sm3dlPicaCompositionDomain::Ui &&
                       previousDraw.CompositionDomain != Sm3dlPicaCompositionDomain::Ui &&
                       (currentDraw.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
                        currentDraw.Composition.Layer == Sm3dlPicaCompositionLayer::Unknown) &&
                       (previousDraw.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
                        previousDraw.Composition.Layer == Sm3dlPicaCompositionLayer::Unknown)) {
                const auto isOpaque3dDepthTested = [](const Sm3dlPicaVulkanDrawPlan& d) noexcept {
                    const auto& om = d.State.OutputMerger;
                    return om.ColorWriteMask != 0U && !om.Blend.Enabled &&
                           om.Depth.TestEnabled && om.Depth.WriteEnabled &&
                           om.Depth.Compare != Sm3dlPicaCompareFunction::Always;
                };
                if (isOpaque3dDepthTested(currentDraw) && isOpaque3dDepthTested(previousDraw)) {
                    const auto& prevFloats = previousDraw.VertexShader.Uniforms.Floats;
                    const auto& curFloats = currentDraw.VertexShader.Uniforms.Floats;
                    std::optional<Fast::Renderer3ds::PicaCameraTemporalDelta> camera;
                    if (currentProgram->Hooks.Transform.Available() &&
                        currentProgram->Hooks.Transform == previousProgram->Hooks.Transform) {
                        camera = Fast::Renderer3ds::MeasurePicaRigidViewTemporalDelta(
                            currentProgram->Hooks.Transform, prevFloats, curFloats);
                    } else if (currentDraw.VertexShader.StateKey == previousDraw.VertexShader.StateKey) {
                        const Dp4CameraUniformRows dp4Rows = FindDp4CameraUniformRows(*currentProgram);
                        size_t projRow = 0U;
                        size_t viewRow = 0U;
                        bool hasPair = false;
                        if (dp4Rows.HasProjection && dp4Rows.HasView) {
                            projRow = dp4Rows.ProjectionFirstRow;
                            viewRow = dp4Rows.ViewFirstRow;
                            hasPair = true;
                        } else if (dp4Rows.HasProjection && dp4Rows.ProjectionFirstRow + 7U <= prevFloats.size()) {
                            projRow = dp4Rows.ProjectionFirstRow;
                            viewRow = dp4Rows.ProjectionFirstRow + 4U;
                            hasPair = true;
                        } else if (!currentProgram->ProgramWords &&
                                   HasPerspectiveProjectionAt(prevFloats, 0U) &&
                                   HasPerspectiveProjectionAt(curFloats, 0U)) {
                            projRow = 0U;
                            viewRow = 4U;
                            hasPair = true;
                        }
                        if (hasPair && projRow + 4U <= prevFloats.size() && viewRow + 3U <= prevFloats.size() &&
                            HasPerspectiveProjectionAt(prevFloats, projRow) &&
                            HasPerspectiveProjectionAt(curFloats, projRow) &&
                            isUniformScaledRigid3x4(&prevFloats[viewRow]) &&
                            isUniformScaledRigid3x4(&curFloats[viewRow])) {
                            using Fast::Renderer3ds::PicaCameraTemporalDetail::RowSlice;
                            camera = Fast::Renderer3ds::PicaCameraTemporalDetail::MeasurePicaCameraTemporalDeltaRows(
                                RowSlice<decltype(prevFloats)>{prevFloats, viewRow},
                                RowSlice<decltype(curFloats)>{curFloats, viewRow},
                                RowSlice<decltype(prevFloats)>{prevFloats, projRow},
                                RowSlice<decltype(curFloats)>{curFloats, projRow});
                        }
                    }
                    if (camera) {
                        ++stats.CameraMatchedDraws;
                        if (camera->Discontinuous()) ++stats.CameraDiscontinuousDraws;
                    }
                }
            }
        }
    }
    if (jumpRule || moveBuildingStore.HasEntries) {
        moveBuildingStore.Sequence = current.Sequence;
        std::swap(moveHistoryStore, moveBuildingStore);
    } else {
        moveHistoryStore.Sequence = ~0ULL;
    }
    if (!topTargetDeltas.empty()) {
        const size_t medianIndex = topTargetDeltas.size() / 2U;
        const size_t p90Index = ((topTargetDeltas.size() - 1U) * 9U) / 10U;
        std::nth_element(topTargetDeltas.begin(),
                         topTargetDeltas.begin() + static_cast<std::ptrdiff_t>(medianIndex),
                         topTargetDeltas.end());
        stats.MedianNormalizedContinuousDelta = topTargetDeltas[medianIndex];
        if (p90Index == medianIndex) {
            stats.P90NormalizedContinuousDelta = stats.MedianNormalizedContinuousDelta;
        } else if (p90Index > medianIndex) {
            std::nth_element(topTargetDeltas.begin() + static_cast<std::ptrdiff_t>(medianIndex) + 1,
                             topTargetDeltas.begin() + static_cast<std::ptrdiff_t>(p90Index),
                             topTargetDeltas.end());
            stats.P90NormalizedContinuousDelta = topTargetDeltas[p90Index];
        } else {
            std::nth_element(topTargetDeltas.begin(),
                             topTargetDeltas.begin() + static_cast<std::ptrdiff_t>(p90Index),
                             topTargetDeltas.begin() + static_cast<std::ptrdiff_t>(medianIndex));
            stats.P90NormalizedContinuousDelta = topTargetDeltas[p90Index];
        }
    }
    static const bool trace = std::getenv("SM3DL_VISUAL_TRANSITION_DIAGNOSTICS") != nullptr;
    if (trace && stats.CameraDiscontinuousDraws != 0) {
        std::fprintf(stderr, "[visual-camera-cut] previous=%llu current=%llu camera_draws=%zu cut_draws=%zu coverage=%.4f rejected=%u\n",
            static_cast<unsigned long long>(previous.Sequence), static_cast<unsigned long long>(current.Sequence),
            stats.CameraMatchedDraws, stats.CameraDiscontinuousDraws, stats.MatchedDrawCoverage,
            stats.CameraDiscontinuousDraws * 2U >= stats.CameraMatchedDraws ? 1U : 0U);
    }
    return stats;
}

struct VisualSceneLightInterpolation {
    using Snapshot = Fast::Renderer3ds::PicaScenePointLights;
    std::shared_ptr<const Snapshot> Previous, Current, Sampled;
    using DirectionalSnapshot = Fast::Renderer3ds::PicaSceneDirectionalLights;
    std::shared_ptr<const DirectionalSnapshot> PreviousDirectionals, CurrentDirectionals, SampledDirectionals;

    std::shared_ptr<const DirectionalSnapshot> ResolveDirectionals(
        const std::shared_ptr<const DirectionalSnapshot>& previous,
        const std::shared_ptr<const DirectionalSnapshot>& current, float alpha) {
        if (!previous || !current || previous == current || alpha >= 1.0F) return current;
        // Never across a discontinuity of the scene's light.
        if (previous->ContinuityEpoch != current->ContinuityEpoch) return current;
        if (PreviousDirectionals == previous && CurrentDirectionals == current) return SampledDirectionals;
        auto sample = std::make_shared<DirectionalSnapshot>(*current);
        if (previous->ShadowCasterIdentity == current->ShadowCasterIdentity)
            sample->ShadowStrength = InterpolateFinite(previous->ShadowStrength, current->ShadowStrength, alpha);
        for (uint32_t i = 0; i < sample->Count; ++i) {
            auto& light = sample->Lights[i];
            const auto end = previous->Lights.begin() + previous->Count;
            const auto found = std::find_if(previous->Lights.begin(), end, [&](const auto& before) {
                return before.SourceIdentity == light.SourceIdentity;
            });
            if (found == end) continue;
            for (size_t channel = 0; channel < 3; ++channel) {
                light.DirectionTowardSource[channel] = InterpolateFinite(
                    found->DirectionTowardSource[channel], light.DirectionTowardSource[channel], alpha);
                light.Color[channel] = InterpolateFinite(found->Color[channel], light.Color[channel], alpha);
            }
        }
        PreviousDirectionals = previous;
        CurrentDirectionals = current;
        SampledDirectionals = std::move(sample);
        return SampledDirectionals;
    }

    std::shared_ptr<const Snapshot> Resolve(const std::shared_ptr<const Snapshot>& previous,
                                          const std::shared_ptr<const Snapshot>& current, float alpha) {
        if (!previous || !current || previous == current || alpha >= 1.0F) return current;
        if (Previous == previous && Current == current) return Sampled;
        auto sample = std::make_shared<Snapshot>(*current);
        for (uint32_t i = 0; i < sample->Count; ++i) {
            auto& light = sample->Lights[i];
            const auto end = previous->Lights.begin() + previous->Count;
            const auto found = std::find_if(previous->Lights.begin(), end, [&](const auto& before) {
                return before.SourceIdentity == light.SourceIdentity && before.Group == light.Group;
            });
            if (found == end) continue;
            for (size_t channel = 0; channel < 3; ++channel) {
                light.PositionWorld[channel] = InterpolateFinite(found->PositionWorld[channel], light.PositionWorld[channel], alpha);
                light.Color[channel] = InterpolateFinite(found->Color[channel], light.Color[channel], alpha);
            }
            light.Radius = InterpolateFinite(found->Radius, light.Radius, alpha);
        }
        Previous = previous;
        Current = current;
        Sampled = std::move(sample);
        return Sampled;
    }
};

void InterpolateVisualLightBinding(
    const Fast::Renderer3ds::PicaNativeLightBinding& previous,
    const Fast::Renderer3ds::PicaNativeLightBinding& current, float alpha,
    Fast::Renderer3ds::PicaNativeLightBinding& output, VisualSceneLightInterpolation& scenePoints) {
    output = current;
    alpha = std::clamp(alpha, 0.0F, 1.0F);
    output.ScenePoints = scenePoints.Resolve(previous.ScenePoints, current.ScenePoints, alpha);
    output.SceneDirectionals = scenePoints.ResolveDirectionals(previous.SceneDirectionals, current.SceneDirectionals, alpha);
    if (previous.WorldToView && current.WorldToView) {
        for (size_t component = 0; component < output.WorldToView->size(); ++component)
            (*output.WorldToView)[component] = InterpolateFinite(
                (*previous.WorldToView)[component], (*current.WorldToView)[component], alpha);
    } else {
        // Do not associate an interpolated pose with an unpaired live camera.
        output.WorldToView.reset();
    }
    for (size_t slot = 0; slot < output.Sources.size(); ++slot) {
        const auto& before = previous.Sources[slot];
        const auto& after = current.Sources[slot];
        if (before.SourceIdentity == 0U || before.SourceIdentity != after.SourceIdentity ||
            before.Kind != after.Kind) continue;
        auto& light = output.Sources[slot];
        for (size_t component = 0; component < 3U; ++component) {
            light.PositionWorld[component] = InterpolateFinite(before.PositionWorld[component], after.PositionWorld[component], alpha);
            light.UnattenuatedColor[component] = InterpolateFinite(before.UnattenuatedColor[component], after.UnattenuatedColor[component], alpha);
            light.ReferenceColor[component] = InterpolateFinite(before.ReferenceColor[component], after.ReferenceColor[component], alpha);
        }
        light.Radius = InterpolateFinite(before.Radius, after.Radius, alpha);
    }
}

// The bone-index walk of CmbPaletteSlots: the palette slots the draw's
// vertices address, or nothing for an address it cannot prove.
std::optional<uint32_t> CmbPaletteVertexSlots(
    const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanVertexAttribute& left,
    const Sm3dlPicaVulkanDrawPlan& current, const Sm3dlPicaVulkanVertexAttribute& right, size_t influences) {
    const auto indices = current.ResolvedIndexBytes();
    const size_t indexSize = current.IndicesAre16Bit ? 2 : 1;
    if (current.Indexed && current.VertexCount > indices.size() / indexSize) return {};
    VisualAttributeReader from, to;
    // Every read fails alike when an attribute cannot be read at all (the
    // walk reads at least once: VertexCount and influences are nonzero).
    if (!from.Bind(previous, left) || !to.Bind(current, right)) return {};
    const uint8_t* const indexBytes = indices.data();
    const bool indexed = current.Indexed;
    const int64_t baseVertex = current.BaseVertex;
    const size_t vertexCount = current.VertexCount;
    uint32_t selected = 0;

    if (!from.PerInstance && !to.PerInstance && from.Format == to.Format) {
        const size_t minRecords = std::min(from.Records, to.Records);
        const uint8_t* const fromBase = from.Bytes + from.Offset;
        const uint8_t* const toBase = to.Bytes + to.Offset;
        const size_t fromStride = from.Stride;
        const size_t toStride = to.Stride;
        const bool sameStream = (fromBase == toBase && fromStride == toStride);

        auto walkVertices = [&](auto&& checkVertex) -> std::optional<uint32_t> {
            if (!indexed) {
                if (vertexCount > minRecords) return {};
                for (size_t i = 0; i < vertexCount; ++i) {
                    if (!checkVertex(i)) return {};
                }
            } else if (indexSize == 2U) {
                if (baseVertex >= 0) {
                    const size_t base = static_cast<size_t>(baseVertex);
                    for (size_t i = 0; i < vertexCount; ++i) {
                        uint16_t raw = 0;
                        std::memcpy(&raw, indexBytes + i * 2U, 2U);
                        const size_t v = static_cast<size_t>(raw) + base;
                        if (v >= minRecords || !checkVertex(v)) return {};
                    }
                } else {
                    for (size_t i = 0; i < vertexCount; ++i) {
                        uint16_t raw = 0;
                        std::memcpy(&raw, indexBytes + i * 2U, 2U);
                        const int64_t v = static_cast<int64_t>(raw) + baseVertex;
                        if (v < 0 || static_cast<size_t>(v) >= minRecords ||
                            !checkVertex(static_cast<size_t>(v))) {
                            return {};
                        }
                    }
                }
            } else {
                if (baseVertex >= 0) {
                    const size_t base = static_cast<size_t>(baseVertex);
                    for (size_t i = 0; i < vertexCount; ++i) {
                        const size_t v = static_cast<size_t>(indexBytes[i]) + base;
                        if (v >= minRecords || !checkVertex(v)) return {};
                    }
                } else {
                    for (size_t i = 0; i < vertexCount; ++i) {
                        const int64_t v = static_cast<int64_t>(indexBytes[i]) + baseVertex;
                        if (v < 0 || static_cast<size_t>(v) >= minRecords ||
                            !checkVertex(static_cast<size_t>(v))) {
                            return {};
                        }
                    }
                }
            }
            return selected;
        };

        switch (from.Format) {
        case Sm3dlPicaVertexFormat::UnsignedByte:
            if (sameStream) {
                return walkVertices([&](size_t v) noexcept {
                    const uint8_t* tp = toBase + v * toStride;
                    for (size_t c = 0; c < influences; ++c) {
                        const uint8_t b = tp[c];
                        if (b >= 10U) return false;
                        selected |= 1U << b;
                    }
                    return true;
                });
            }
            return walkVertices([&](size_t v) noexcept {
                const uint8_t* fp = fromBase + v * fromStride;
                const uint8_t* tp = toBase + v * toStride;
                for (size_t c = 0; c < influences; ++c) {
                    const uint8_t b = tp[c];
                    if (fp[c] != b || b >= 10U) return false;
                    selected |= 1U << b;
                }
                return true;
            });
        case Sm3dlPicaVertexFormat::SignedByte:
            if (sameStream) {
                return walkVertices([&](size_t v) noexcept {
                    const uint8_t* tp = toBase + v * toStride;
                    for (size_t c = 0; c < influences; ++c) {
                        const unsigned b = static_cast<unsigned>(static_cast<int8_t>(tp[c]));
                        if (b >= 10U) return false;
                        selected |= 1U << b;
                    }
                    return true;
                });
            }
            return walkVertices([&](size_t v) noexcept {
                const uint8_t* fp = fromBase + v * fromStride;
                const uint8_t* tp = toBase + v * toStride;
                for (size_t c = 0; c < influences; ++c) {
                    const int8_t a = static_cast<int8_t>(fp[c]);
                    const int8_t b = static_cast<int8_t>(tp[c]);
                    if (a != b || static_cast<unsigned>(b) >= 10U) return false;
                    selected |= 1U << static_cast<unsigned>(b);
                }
                return true;
            });
        case Sm3dlPicaVertexFormat::SignedShort:
            if (sameStream) {
                return walkVertices([&](size_t v) noexcept {
                    const uint8_t* tp = toBase + v * toStride;
                    for (size_t c = 0; c < influences; ++c) {
                        int16_t b = 0;
                        std::memcpy(&b, tp + c * 2U, 2U);
                        if (static_cast<unsigned>(b) >= 10U) return false;
                        selected |= 1U << static_cast<unsigned>(b);
                    }
                    return true;
                });
            }
            return walkVertices([&](size_t v) noexcept {
                const uint8_t* fp = fromBase + v * fromStride;
                const uint8_t* tp = toBase + v * toStride;
                for (size_t c = 0; c < influences; ++c) {
                    int16_t a = 0, b = 0;
                    std::memcpy(&a, fp + c * 2U, 2U);
                    std::memcpy(&b, tp + c * 2U, 2U);
                    if (a != b || static_cast<unsigned>(b) >= 10U) return false;
                    selected |= 1U << static_cast<unsigned>(b);
                }
                return true;
            });
        case Sm3dlPicaVertexFormat::Float:
            return walkVertices([&](size_t v) noexcept {
                const uint8_t* fp = fromBase + v * fromStride;
                const uint8_t* tp = toBase + v * toStride;
                for (size_t c = 0; c < influences; ++c) {
                    float a = 0.0F, b = 0.0F;
                    std::memcpy(&a, fp + c * 4U, 4U);
                    std::memcpy(&b, tp + c * 4U, 4U);
                    if (!(b >= 0.0F && b < 10.0F) || a != b) return false;
                    const uint32_t u = static_cast<uint32_t>(b);
                    if (static_cast<float>(u) != b) return false;
                    selected |= 1U << u;
                }
                return true;
            });
        }
    }

    for (size_t i = 0; i < vertexCount; ++i) {
        int64_t vertex = static_cast<int64_t>(i);
        if (indexed) {
            vertex = indexBytes[i * indexSize];
            if (indexSize == 2) vertex |= int64_t(indexBytes[i * indexSize + 1]) << 8;
            vertex += baseVertex;
        }
        if (vertex < 0) return {};
        for (size_t component = 0; component < influences; ++component) {
            float a = 0.0F, b = 0.0F;
            // Reject fractional, wrapped and out-of-palette addresses instead
            // of approximating PICA's MOVA/wrap semantics with a guessed span.
            if (!from.Read(size_t(vertex), component, a) || !to.Read(size_t(vertex), component, b) ||
                !(b >= 0.0F && b < 10.0F) || a != b) {
                return {};
            }
            const uint32_t u = static_cast<uint32_t>(b);
            if (static_cast<float>(u) != b) return {};
            selected |= 1U << u;
        }
    }
    return selected;
}

// CmbPaletteVertexSlots of the previous transition, keyed by immutable shared
// bytes (held here, so they cannot be freed and reused) and layout. Immune to
// draw-index shifts and deduplicates repeated buffers within the same frame.
struct CmbSlotsMemo {
    std::shared_ptr<const std::vector<uint8_t>> PreviousBytes, CurrentBytes, Indices;
    std::array<uint64_t, 8> Layout{};
    uint64_t Hash = 0U;
    uint64_t LastUsedGeneration = 0U;
    std::optional<uint32_t> Result;
};

std::array<uint64_t, 8> CmbSlotsLayout(
    const Sm3dlPicaVulkanVertexBinding& prevBinding, const Sm3dlPicaVulkanVertexAttribute& left,
    const Sm3dlPicaVulkanVertexBinding& curBinding, const Sm3dlPicaVulkanVertexAttribute& right,
    const Sm3dlPicaVulkanDrawPlan& current, size_t influences) noexcept {
    const auto bindingBits = [](const Sm3dlPicaVulkanVertexBinding& binding) noexcept {
        return (uint64_t(binding.ByteStride) << 8) | uint64_t(binding.InputRate == Sm3dlPicaVertexInputRate::PerInstance);
    };
    const auto sliceBits = [](const Sm3dlPicaVulkanVertexBinding& binding) noexcept {
        return (uint64_t(binding.SharedByteOffset) << 32) | uint64_t(binding.SharedByteSize);
    };
    const auto attributeBits = [](const Sm3dlPicaVulkanVertexAttribute& attribute) noexcept {
        return (uint64_t(attribute.Binding) << 48) | (uint64_t(static_cast<uint8_t>(attribute.Format)) << 40) |
               (uint64_t(attribute.ComponentCount) << 32) | uint64_t(attribute.ByteOffset);
    };
    return {bindingBits(prevBinding), bindingBits(curBinding), attributeBits(left), attributeBits(right),
            (uint64_t(current.VertexCount) << 8) | (current.Indexed ? 2U : 0U) | (current.IndicesAre16Bit ? 1U : 0U),
            (uint64_t(uint32_t(current.BaseVertex)) << 8) | uint64_t(influences),
            sliceBits(prevBinding), sliceBits(curBinding)};
}

inline uint64_t HashCmbSlotsKey(const std::vector<uint8_t>* previousBytes,
                                const std::vector<uint8_t>* currentBytes,
                                const std::vector<uint8_t>* indices,
                                const std::array<uint64_t, 8>& layout) noexcept {
    auto mix = [](uint64_t x) noexcept {
        x ^= x >> 33U;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33U;
        x *= 0xC4CEB9FE1A85EC53ULL;
        return x ^ (x >> 33U);
    };
    uint64_t h = mix(reinterpret_cast<uintptr_t>(previousBytes));
    h = mix(h ^ (reinterpret_cast<uintptr_t>(currentBytes) + 0x9E3779B97F4A7C15ULL));
    h = mix(h ^ (reinterpret_cast<uintptr_t>(indices) + 0xBF58476D1CE4E5B9ULL));
    for (uint64_t word : layout) {
        h ^= word + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    }
    return mix(h);
}

struct CmbSlotsCache {
    static constexpr size_t kPruneThreshold = 512U;
    static constexpr uint64_t kStaleGenerations = 4U;

    std::vector<CmbSlotsMemo> Entries;
    std::vector<int32_t> Table;
    uint64_t Generation = 0U;

    static size_t TableSizeFor(size_t entries) noexcept {
        size_t size = 32U;
        while (size < entries * 2U + 8U) size <<= 1U;
        return size;
    }

    void RebuildTable() {
        if (Entries.empty()) {
            Table.clear();
            return;
        }
        const size_t size = TableSizeFor(Entries.size());
        Table.assign(size, -1);
        const size_t mask = size - 1U;
        for (size_t i = 0; i < Entries.size(); ++i) {
            size_t slot = static_cast<size_t>(Entries[i].Hash) & mask;
            while (Table[slot] >= 0) slot = (slot + 1U) & mask;
            Table[slot] = static_cast<int32_t>(i);
        }
    }

    CmbSlotsMemo* Lookup(uint64_t hash,
                         const std::vector<uint8_t>* previousBytes,
                         const std::vector<uint8_t>* currentBytes,
                         const std::vector<uint8_t>* indices,
                         const std::array<uint64_t, 8>& layout) noexcept {
        if (Table.empty()) return nullptr;
        const size_t mask = Table.size() - 1U;
        size_t slot = static_cast<size_t>(hash) & mask;
        while (true) {
            const int32_t idx = Table[slot];
            if (idx < 0) return nullptr;
            auto& memo = Entries[static_cast<size_t>(idx)];
            if (memo.Hash == hash && memo.PreviousBytes.get() == previousBytes &&
                memo.CurrentBytes.get() == currentBytes && memo.Indices.get() == indices &&
                memo.Layout == layout) {
                memo.LastUsedGeneration = Generation;
                return &memo;
            }
            slot = (slot + 1U) & mask;
        }
    }

    void Insert(CmbSlotsMemo&& memo) {
        memo.LastUsedGeneration = Generation;
        const size_t idx = Entries.size();
        Entries.push_back(std::move(memo));
        if (Table.empty() || Entries.size() * 2U + 4U >= Table.size()) {
            RebuildTable();
            return;
        }
        const size_t mask = Table.size() - 1U;
        size_t slot = static_cast<size_t>(Entries[idx].Hash) & mask;
        while (Table[slot] >= 0) slot = (slot + 1U) & mask;
        Table[slot] = static_cast<int32_t>(idx);
    }

    void Begin(size_t /*expectedEntries*/) {
        ++Generation;
        if (Entries.size() >= kPruneThreshold) {
            size_t write = 0U;
            for (size_t read = 0U; read < Entries.size(); ++read) {
                if (Generation - Entries[read].LastUsedGeneration <= kStaleGenerations) {
                    if (write != read) {
                        Entries[write] = std::move(Entries[read]);
                    }
                    ++write;
                }
            }
            if (write < Entries.size()) {
                Entries.resize(write);
                RebuildTable();
            } else if (Entries.size() >= kPruneThreshold * 2U) {
                Clear();
            }
        }
    }

    void Clear() {
        Entries.clear();
        Table.clear();
    }
};

struct CmbSlotsContext {
    CmbSlotsCache* Cache = nullptr;
    size_t PreviousIndex = 0;
    size_t CurrentIndex = 0;
};

// Return a conservative exact mask of the slots referenced by this draw.
// A missing snapshot or an unfamiliar addressing mode disables factoring;
// selecting rigid-looking rows from an unknown active palette could separate
// a joint shared with an excluded, non-rigid matrix.
std::optional<uint32_t> CmbPaletteSlots(
    const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
    const CmbSlotsContext* context = nullptr) {
    const auto& a = previous.VertexShader.Uniforms;
    const auto& b = current.VertexShader.Uniforms;
    if (a.BooleanMask != b.BooleanMask || a.Integers != b.Integers) return {};
    for (size_t row : {89U, 92U, 93U, 94U, 95U}) if (a.Floats[row] != b.Floats[row]) return {};
    if (b.Floats[93] != std::array<float,4>{0,1,2,3} ||
        b.Floats[95][0] != 3.0F || b.Floats[95][1] != 4.0F ||
        (b.Floats[89][3] != 0.0F && b.Floats[89][3] != 1.0F)) return {};
    if (!(b.BooleanMask & 4U)) return 1U; // unskinned CMB: c20..22 only
    size_t influences = 1;
    if (b.BooleanMask & 8U) {
        const float count = b.Floats[92][3];
        if (count != 2.0F && count != 3.0F && count != 4.0F) return {};
        influences = static_cast<size_t>(count);
    }
    const auto findAttribute = [](const auto& plan, uint8_t location) -> const Sm3dlPicaVulkanVertexAttribute* {
        const auto it = std::find_if(plan.VertexAttributes.begin(), plan.VertexAttributes.end(),
            [=](const auto& attribute) { return attribute.Location == location; });
        return it == plan.VertexAttributes.end() ? nullptr : &*it;
    };
    const auto* left = findAttribute(previous,6), *right = findAttribute(current,6);
    if (!left || !right || left->ComponentCount < influences || right->ComponentCount < influences ||
        !current.VertexCount || previous.VertexCount != current.VertexCount ||
        previous.Indexed != current.Indexed || previous.BaseVertex != current.BaseVertex ||
        previous.IndicesAre16Bit != current.IndicesAre16Bit || !EqualIndexBytes(previous,current)) return {};
    if (context == nullptr || context->Cache == nullptr) {
        return CmbPaletteVertexSlots(previous, *left, current, *right, influences);
    }
    const auto* prevBinding = FindVertexBinding(previous, left->Binding);
    const auto* curBinding = FindVertexBinding(current, right->Binding);
    const bool sharedIndices = !current.Indexed || current.SharedIndexBytes != nullptr;
    if (prevBinding == nullptr || curBinding == nullptr ||
        prevBinding->SharedBytes == nullptr || curBinding->SharedBytes == nullptr || !sharedIndices) {
        return CmbPaletteVertexSlots(previous, *left, current, *right, influences);
    }
    auto& cache = *context->Cache;
    const auto layout = CmbSlotsLayout(*prevBinding, *left, *curBinding, *right, current, influences);
    const auto* prevPtr = prevBinding->SharedBytes.get();
    const auto* curPtr = curBinding->SharedBytes.get();
    const auto* indices = current.Indexed ? current.SharedIndexBytes.get() : nullptr;
    const uint64_t hash = HashCmbSlotsKey(prevPtr, curPtr, indices, layout);
    if (const auto* hit = cache.Lookup(hash, prevPtr, curPtr, indices, layout)) {
        return hit->Result;
    }
    const std::optional<uint32_t> result = CmbPaletteVertexSlots(previous, *left, current, *right, influences);
    cache.Insert(CmbSlotsMemo{
        prevBinding->SharedBytes,
        curBinding->SharedBytes,
        current.Indexed ? current.SharedIndexBytes : nullptr,
        layout,
        hash,
        0U,
        result,
    });
    return result;
}

bool CmbAffineLayouts(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current) {
    const auto& from = previous.VertexShader.TemporalProgram;
    const auto& to = current.VertexShader.TemporalProgram;
    return from && to && from->AffineLayout == kSm3dlCmbAffineLayout && to->AffineLayout == from->AffineLayout;
}

using VisualUniformFloats = decltype(Sm3dlPicaVertexUniformState{}.Floats);
using VisualMatrixBits = std::array<uint32_t, 12>;

VisualMatrixBits AffineBits(const VisualUniformFloats& floats, size_t first) {
    VisualMatrixBits bits;
    std::memcpy(bits.data(), floats[first].data(), 12U * sizeof(uint32_t));
    return bits;
}

// A draw's referenced palette slots and the left motion it shares with the
// other draws of its actor, prepared once per transition (they do not depend
// on the sample's alpha). A draw of the actor that has no previous match
// carries a reconstructed previous palette instead of being shown at the new
// pose.
struct VisualFactoredPalette {
    uint32_t Selected = 0U;
    int32_t MotionIndex = -1;           // >= 0: index into Motions; -2: known failed; -1: uncomputed
    int32_t ModelViewMotionIndex = -1;  // >= 0: index into Motions; -2: known failed; -1: uncomputed
    int32_t CarriedIndex = -1;
    bool Prepared = false;
    bool HasSelected = false;
};

struct VisualPreparedRigidMotion {
    Fast::Renderer3ds::PicaRigidMotionRows Motion;
    Fast::Renderer3ds::PicaRigidMotionRows Inverse;
};

struct VisualFactoredPaletteSet {
    std::vector<VisualFactoredPalette> Draws;
    std::vector<VisualPreparedRigidMotion> Motions;
    std::vector<VisualUniformFloats> Carried;

    bool empty() const noexcept { return Draws.empty(); }
    void clear() noexcept {
        Draws.clear();
        Motions.clear();
        Carried.clear();
    }
    const Fast::Renderer3ds::PicaRigidMotionRows* MotionOf(const VisualFactoredPalette& entry) const noexcept {
        return entry.MotionIndex >= 0 ? &Motions[static_cast<size_t>(entry.MotionIndex)].Motion : nullptr;
    }
    const VisualPreparedRigidMotion* PreparedMotionAt(int32_t motionIndex) const noexcept {
        return motionIndex >= 0 ? &Motions[static_cast<size_t>(motionIndex)] : nullptr;
    }
    const VisualUniformFloats* CarriedOf(const VisualFactoredPalette& entry) const noexcept {
        return entry.CarriedIndex >= 0 ? &Carried[static_cast<size_t>(entry.CarriedIndex)] : nullptr;
    }
};

// Per-sample lazy cache of Screw(Motion, alpha) over the transition's deduplicated
// rigid motions. Allocated on the stack of each Sample call (thread-safe, zero
// heap allocation for up to 64 unique motions).
struct VisualSampleMotionCache {
    const VisualFactoredPaletteSet* Set = nullptr;
    double Alpha = 0.0;
    std::array<Fast::Renderer3ds::PicaRigidMotionRows, 64> InlineScrews;
    std::array<uint8_t, 64> InlineReady{};
    std::vector<Fast::Renderer3ds::PicaRigidMotionRows> OverflowScrews;
    std::vector<uint8_t> OverflowReady;

    void Init(const VisualFactoredPaletteSet& set, float alpha) {
        Set = &set;
        Alpha = double(alpha);
        const size_t n = set.Motions.size();
        if (n <= InlineReady.size()) {
            if (n != 0U) std::memset(InlineReady.data(), 0, n);
        } else {
            std::memset(InlineReady.data(), 0, InlineReady.size());
            OverflowReady.assign(n - InlineReady.size(), 0U);
            OverflowScrews.resize(n - InlineReady.size());
        }
    }

    const Fast::Renderer3ds::PicaRigidMotionRows& ScrewFor(int32_t motionIndex) {
        const size_t idx = static_cast<size_t>(motionIndex);
        if (idx < InlineReady.size()) {
            if (!InlineReady[idx]) {
                InlineScrews[idx] = Fast::Renderer3ds::PicaFactoredDetail::Screw(
                    Set->Motions[idx].Motion, Alpha);
                InlineReady[idx] = 1U;
            }
            return InlineScrews[idx];
        }
        const size_t off = idx - InlineReady.size();
        if (!OverflowReady[off]) {
            OverflowScrews[off] = Fast::Renderer3ds::PicaFactoredDetail::Screw(
                Set->Motions[idx].Motion, Alpha);
            OverflowReady[off] = 1U;
        }
        return OverflowScrews[off];
    }
};

// One actor's draws that share an output space, and the bones they use.
struct VisualPaletteGroup {
    uint64_t Owner = 0;
    uint64_t Lifetime = 0;
    VisualMatrixBits Space{};
    VisualMatrixBits PriorSpace{};
    int32_t MotionIndex = -1;
    // Current bone matrix -> its previous pose (Ambiguous when two draws
    // disagree), each distinct bone once in first-use order.
    struct Bone {
        VisualMatrixBits Current{};
        VisualMatrixBits Prior{};
        bool Ambiguous = false;
    };
    std::vector<Bone> Bones;
    std::vector<Fast::Renderer3ds::PicaAffineEndpoints> Matrices;

    const Bone* FindBone(const VisualMatrixBits& current) const {
        for (const auto& bone : Bones)
            if (bone.Current == current) return &bone;
        return nullptr;
    }
};

// ShareVisualPaletteMotions' storage, kept between transitions.
struct VisualPaletteScratch {
    struct ModelViewMemo {
        VisualMatrixBits Before{};
        VisualMatrixBits After{};
        uint64_t Hash = 0ULL;
        int32_t MotionIndex = -2;
    };
    struct UngroupedPaletteMemo {
        uint64_t Hash = 0ULL;
        uint32_t Selected = 0U;
        uint32_t PaletteFirstUniform = 0U;
        uint32_t DrawIndex = 0U;
        int32_t MotionIndex = -2;
    };
    std::vector<VisualPaletteGroup> Groups;   // the first GroupCount are live
    size_t GroupCount = 0;
    std::vector<int32_t> GroupOfDraw;
    std::vector<ModelViewMemo> ModelViews;
    std::vector<int32_t> ModelViewBuckets;
    std::vector<UngroupedPaletteMemo> UngroupedPalettes;
    std::vector<int32_t> UngroupedBuckets;
    CmbSlotsCache Slots;

    VisualPaletteGroup* Find(uint64_t owner, uint64_t lifetime, const VisualMatrixBits& space) {
        for (size_t index = 0; index < GroupCount; ++index) {
            auto& group = Groups[index];
            if (group.Owner == owner && group.Lifetime == lifetime && group.Space == space) return &group;
        }
        return nullptr;
    }
    VisualPaletteGroup& Add(uint64_t owner, uint64_t lifetime, const VisualMatrixBits& space) {
        if (GroupCount == Groups.size()) Groups.emplace_back();
        auto& group = Groups[GroupCount++];
        group.Owner = owner;
        group.Lifetime = lifetime;
        group.Space = space;
        group.PriorSpace = {};
        group.MotionIndex = -1;
        group.Bones.clear();
        group.Matrices.clear();
        return group;
    }
};

// An actor is drawn in pieces (body, hands, attachments) whose palettes can
// share joints across draws: the hand continues the arm. The factored proof
// keeps such a joint only if both draws use the SAME left motion, so the
// draws of one actor whose palettes share an output space (equal model-view
// rows, the same at both endpoints for every member) take one motion: the
// least-residual motion over all the actor's bones, the body's rather than a
// swinging limb's (PicaLeastResidualMotion). Native actor evidence (owner and
// lifetime) defines the actor; without it each draw keeps its own reference.
//
// The game also swaps pieces between frames (e.g. open and closed hands
// when a character turns). Such a draw has no previous match: shown at its new pose
// while the rest of the actor is still in between, it would come off the
// body for that sample. It is interpolated from a previous palette rebuilt
// from the actor: a bone the actor's matched draws also use this frame (the
// same matrix) takes that bone's previous pose, so both copies move together;
// any other bone is carried by the actor's common motion (inverse(D) * N1).
// `result` is overwritten; its storage is reused (compact entries per draw
// with deduplicated rigid motions, precomputed inverses, and carried palettes
// stored out of line).
void ShareVisualPaletteMotions(
    const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
    const std::vector<std::optional<VisualDrawMatch>>& previousByCurrent,
    VisualFactoredPaletteSet& result, VisualPaletteScratch& scratch) {
    const size_t drawCount = current.Draws.size();
    const auto* const previousDraws = previous.Draws.data();
    const auto* const currentDraws = current.Draws.data();
    bool hasCmbLayout = false;
    for (size_t index = 0; index < drawCount; ++index) {
        const auto& match = previousByCurrent[index];
        if (!match) continue;
        if (CmbAffineLayouts(previousDraws[match->PreviousIndex], currentDraws[index])) {
            hasCmbLayout = true;
            break;
        }
    }
    if (!hasCmbLayout) {
        result.clear();
        scratch.GroupCount = 0;
        scratch.ModelViews.clear();
        scratch.UngroupedPalettes.clear();
        scratch.Slots.Clear();
        return;
    }
    result.Draws.assign(drawCount, VisualFactoredPalette{});
    result.Motions.clear();
    result.Carried.clear();
    scratch.GroupCount = 0;
    scratch.GroupOfDraw.assign(drawCount, -1);
    scratch.ModelViews.clear();
    scratch.UngroupedPalettes.clear();
    size_t bucketCap = 32U;
    while (bucketCap < drawCount * 2U) {
        bucketCap <<= 1U;
    }
    const size_t bucketMask = bucketCap - 1U;
    scratch.ModelViewBuckets.assign(bucketCap, -1);
    scratch.UngroupedBuckets.assign(bucketCap, -1);
    scratch.Slots.Begin(drawCount);
    const auto endpoints = [](const VisualUniformFloats& before, const VisualUniformFloats& after, size_t first) {
        Fast::Renderer3ds::PicaAffineEndpoints matrix;
        for (size_t row = 0; row < 3; ++row) for (size_t c = 0; c < 4; ++c) {
            matrix[0][row][c] = before[first + row][c];
            matrix[1][row][c] = after[first + row][c];
        }
        return matrix;
    };
    const auto hashRows3AndCheckFinite = [](const std::array<float, 4>* rows,
                                            uint64_t& hash,
                                            uint64_t& nonFinite) noexcept {
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15ULL;
        const auto* bytes = reinterpret_cast<const uint8_t*>(rows);
        for (size_t w = 0; w < 6U; ++w) {
            uint64_t word = 0ULL;
            std::memcpy(&word, bytes + w * 8U, 8U);
            nonFinite |= (word & kFloatExpMask64) + kFloatExpAdd64;
            hash = (hash ^ word) * kMul;
        }
    };
    const auto resolveModelViewMotion = [&](const VisualUniformFloats& beforeFloats,
                                            const VisualUniformFloats& afterFloats,
                                            size_t mvFirst) -> int32_t {
        if (mvFirst + 3U > beforeFloats.size() || mvFirst + 3U > afterFloats.size()) return -2;
        uint64_t hash = 0x517CC1B727220A95ULL;
        uint64_t nonFinite = 0ULL;
        hashRows3AndCheckFinite(&beforeFloats[mvFirst], hash, nonFinite);
        hashRows3AndCheckFinite(&afterFloats[mvFirst], hash, nonFinite);
        hash ^= hash >> 33U;
        const auto beforeBits = AffineBits(beforeFloats, mvFirst);
        const auto afterBits = AffineBits(afterFloats, mvFirst);
        size_t slot = static_cast<size_t>(hash) & bucketMask;
        while (true) {
            const int32_t idx = scratch.ModelViewBuckets[slot];
            if (idx < 0) break;
            const auto& memo = scratch.ModelViews[static_cast<size_t>(idx)];
            if (memo.Hash == hash &&
                memo.After[3] == afterBits[3] &&
                memo.Before[3] == beforeBits[3] &&
                memo.After == afterBits &&
                memo.Before == beforeBits) {
                return memo.MotionIndex;
            }
            slot = (slot + 1U) & bucketMask;
        }
        int32_t motionIndex = -2;
        if ((nonFinite & kFloatSignBit64) == 0ULL) {
            const auto single = endpoints(beforeFloats, afterFloats, mvFirst);
            if (const auto motion = Fast::Renderer3ds::PicaLeastResidualMotion({&single, 1U})) {
                motionIndex = static_cast<int32_t>(result.Motions.size());
                result.Motions.push_back({*motion, Fast::Renderer3ds::PicaFactoredDetail::InverseRigid(*motion)});
            }
        }
        scratch.ModelViewBuckets[slot] = static_cast<int32_t>(scratch.ModelViews.size());
        scratch.ModelViews.push_back({beforeBits, afterBits, hash, motionIndex});
        return motionIndex;
    };
    // The actor key of a draw: native owner and lifetime, and its output space.
    const auto actorKey = [](const Sm3dlPicaVulkanDrawPlan& plan, VisualMatrixBits& space) {
        const auto& id = plan.Composition.TemporalIdentity;
        if (!id.Available() || id.Owner == 0) return false;
        const auto first = plan.VertexShader.TemporalProgram->AffineLayout.ModelView.FirstUniform;
        space = AffineBits(plan.VertexShader.Uniforms.Floats, first);
        return true;
    };
    for (size_t index = 0; index < drawCount; ++index) {
        const auto& match = previousByCurrent[index];
        if (!match) continue;
        const auto& before = previousDraws[match->PreviousIndex];
        const auto& after = currentDraws[index];
        if (!CmbAffineLayouts(before, after)) continue;
        auto& entry = result.Draws[index];
        entry.Prepared = true;
        const CmbSlotsContext context{&scratch.Slots, match->PreviousIndex, index};
        const auto selectedOpt = CmbPaletteSlots(before, after, &context);
        if (!selectedOpt) continue;
        entry.HasSelected = true;
        entry.Selected = *selectedOpt;
        const auto& layout = after.VertexShader.TemporalProgram->AffineLayout;
        const auto& beforeFloats = before.VertexShader.Uniforms.Floats;
        const auto& afterFloats = after.VertexShader.Uniforms.Floats;
        entry.ModelViewMotionIndex = resolveModelViewMotion(beforeFloats, afterFloats, layout.ModelView.FirstUniform);
        VisualMatrixBits space;
        if (!actorKey(after, space)) continue;
        const auto& id = after.Composition.TemporalIdentity;
        const auto& priorId = before.Composition.TemporalIdentity;
        if (priorId.Owner != id.Owner || priorId.Lifetime != id.Lifetime) continue;
        const auto priorSpace = AffineBits(beforeFloats, layout.ModelView.FirstUniform);
        auto* group = scratch.Find(id.Owner, id.Lifetime, space);
        if (group == nullptr) {
            group = &scratch.Add(id.Owner, id.Lifetime, space);
            group->PriorSpace = priorSpace;
        } else if (group->PriorSpace != priorSpace) {
            continue;
        }
        scratch.GroupOfDraw[index] = static_cast<int32_t>(group - scratch.Groups.data());
        const uint32_t validMask = layout.Palette.MatrixCount >= 32U
                                       ? ~uint32_t{0}
                                       : ((uint32_t{1} << layout.Palette.MatrixCount) - 1U);
        for (uint32_t bitsMask = entry.Selected & validMask; bitsMask != 0U; bitsMask &= bitsMask - 1U) {
            const size_t slot = static_cast<size_t>(std::countr_zero(bitsMask));
            const size_t first = layout.Palette.FirstUniform + 3 * slot;
            const auto prior = AffineBits(beforeFloats, first);
            const auto bits = AffineBits(afterFloats, first);
            auto* bone = const_cast<VisualPaletteGroup::Bone*>(group->FindBone(bits));
            if (bone == nullptr) {
                group->Bones.push_back({bits, prior, false});
                group->Matrices.push_back(endpoints(beforeFloats, afterFloats, first));
            } else if (!bone->Ambiguous && bone->Prior != prior) {
                bone->Ambiguous = true;
            }
        }
    }
    for (size_t index = 0; index < scratch.GroupCount; ++index) {
        auto& group = scratch.Groups[index];
        if (const auto motion = Fast::Renderer3ds::PicaLeastResidualMotion(group.Matrices)) {
            group.MotionIndex = static_cast<int32_t>(result.Motions.size());
            result.Motions.push_back({*motion, Fast::Renderer3ds::PicaFactoredDetail::InverseRigid(*motion)});
        }
    }
    for (size_t index = 0; index < drawCount; ++index) {
        if (scratch.GroupOfDraw[index] >= 0) {
            result.Draws[index].MotionIndex = scratch.Groups[static_cast<size_t>(scratch.GroupOfDraw[index])].MotionIndex;
            continue;
        }
        auto& entry = result.Draws[index];
        if (!entry.HasSelected || entry.ModelViewMotionIndex < 0) continue;
        const auto& match = previousByCurrent[index];
        if (!match) continue;
        const auto& before = previousDraws[match->PreviousIndex];
        const auto& after = currentDraws[index];
        const auto& layout = after.VertexShader.TemporalProgram->AffineLayout;
        const auto& beforeFloats = before.VertexShader.Uniforms.Floats;
        const auto& afterFloats = after.VertexShader.Uniforms.Floats;
        if (!Fast::Renderer3ds::PicaFactoredDetail::ValidFactoredGroup(
                beforeFloats, afterFloats, layout.Palette, entry.Selected)) {
            entry.MotionIndex = -2;
            continue;
        }
        uint64_t hash = (static_cast<uint64_t>(entry.Selected) ^ 0x9E3779B97F4A7C15ULL) *
                        0xBF58476D1CE4E5B9ULL;
        uint64_t nonFinite = 0ULL;
        for (uint32_t mask = entry.Selected; mask != 0U; mask &= mask - 1U) {
            const size_t slot = static_cast<size_t>(std::countr_zero(mask));
            const size_t first = layout.Palette.FirstUniform + 3U * slot;
            hashRows3AndCheckFinite(&beforeFloats[first], hash, nonFinite);
            hashRows3AndCheckFinite(&afterFloats[first], hash, nonFinite);
        }
        if ((nonFinite & kFloatSignBit64) != 0ULL) {
            entry.MotionIndex = -2;
            continue;
        }
        hash ^= hash >> 33U;
        size_t bucketSlot = static_cast<size_t>(hash) & bucketMask;
        bool cacheHit = false;
        while (true) {
            const int32_t idx = scratch.UngroupedBuckets[bucketSlot];
            if (idx < 0) break;
            const auto& memo = scratch.UngroupedPalettes[static_cast<size_t>(idx)];
            if (memo.Hash == hash && memo.Selected == entry.Selected) {
                const auto& memoBefore =
                    previousDraws[previousByCurrent[memo.DrawIndex]->PreviousIndex]
                        .VertexShader.Uniforms.Floats;
                const auto& memoAfter =
                    currentDraws[memo.DrawIndex].VertexShader.Uniforms.Floats;
                bool same = true;
                for (uint32_t mask = entry.Selected; mask != 0U; mask &= mask - 1U) {
                    const size_t slot = static_cast<size_t>(std::countr_zero(mask));
                    const size_t first = layout.Palette.FirstUniform + 3U * slot;
                    const size_t memoFirst = memo.PaletteFirstUniform + 3U * slot;
                    if (!SameFloatRows3Bits(&beforeFloats[first], &memoBefore[memoFirst]) ||
                        !SameFloatRows3Bits(&afterFloats[first], &memoAfter[memoFirst])) {
                        same = false;
                        break;
                    }
                }
                if (same) {
                    entry.MotionIndex = memo.MotionIndex;
                    cacheHit = true;
                    break;
                }
            }
            bucketSlot = (bucketSlot + 1U) & bucketMask;
        }
        if (cacheHit) continue;
        std::array<Fast::Renderer3ds::PicaAffineEndpoints, 32> matrices;
        size_t count = 0;
        for (uint32_t mask = entry.Selected; mask != 0U; mask &= mask - 1U) {
            const size_t slot = static_cast<size_t>(std::countr_zero(mask));
            const size_t first = layout.Palette.FirstUniform + 3U * slot;
            matrices[count++] = endpoints(beforeFloats, afterFloats, first);
        }
        if (const auto motion = Fast::Renderer3ds::PicaLeastResidualMotion({matrices.data(), count})) {
            entry.MotionIndex = static_cast<int32_t>(result.Motions.size());
            result.Motions.push_back({*motion, Fast::Renderer3ds::PicaFactoredDetail::InverseRigid(*motion)});
        } else {
            entry.MotionIndex = -2;
        }
        scratch.UngroupedBuckets[bucketSlot] =
            static_cast<int32_t>(scratch.UngroupedPalettes.size());
        scratch.UngroupedPalettes.push_back(
            {hash, entry.Selected, static_cast<uint32_t>(layout.Palette.FirstUniform),
             static_cast<uint32_t>(index), entry.MotionIndex});
    }
    for (size_t index = 0; index < drawCount; ++index) {
        const auto& after = currentDraws[index];
        if (previousByCurrent[index] || !CmbAffineLayouts(after, after)) continue;
        VisualMatrixBits space;
        if (!actorKey(after, space)) continue;
        const auto& id = after.Composition.TemporalIdentity;
        const auto* found = scratch.Find(id.Owner, id.Lifetime, space);
        if (found == nullptr || found->MotionIndex < 0) continue;
        const CmbSlotsContext context{&scratch.Slots, index, index};
        const auto selected = CmbPaletteSlots(after, after, &context);
        if (!selected) continue;
        const auto& group = *found;
        const auto& motion = result.Motions[static_cast<size_t>(group.MotionIndex)].Motion;
        const auto& layout = after.VertexShader.TemporalProgram->AffineLayout;
        const auto& afterFloats = after.VertexShader.Uniforms.Floats;
        auto& entry = result.Draws[index];
        entry.CarriedIndex = static_cast<int32_t>(result.Carried.size());
        result.Carried.push_back(afterFloats);
        VisualUniformFloats& prior = result.Carried.back();
        // The group's previous model-view: the piece shares the actor's space.
        for (size_t row = 0; row < 3; ++row) for (size_t c = 0; c < 4; ++c)
            prior[layout.ModelView.FirstUniform + row][c] = std::bit_cast<float>(group.PriorSpace[row * 4 + c]);
        const uint32_t validMask = layout.Palette.MatrixCount >= 32U
                                       ? ~uint32_t{0}
                                       : ((uint32_t{1} << layout.Palette.MatrixCount) - 1U);
        for (uint32_t bitsMask = *selected & validMask; bitsMask != 0U; bitsMask &= bitsMask - 1U) {
            const size_t slot = static_cast<size_t>(std::countr_zero(bitsMask));
            const size_t first = layout.Palette.FirstUniform + 3 * slot;
            const auto* bone = group.FindBone(AffineBits(afterFloats, first));
            if (bone != nullptr && !bone->Ambiguous) {
                for (size_t row = 0; row < 3; ++row) for (size_t c = 0; c < 4; ++c)
                    prior[first + row][c] = std::bit_cast<float>(bone->Prior[row * 4 + c]);
                continue;
            }
            // inverse(D) * N1 with D = [R | t]: R^T * (N1 - [0 | t]).
            for (size_t row = 0; row < 3; ++row) for (size_t c = 0; c < 4; ++c) {
                double value = 0.0;
                for (size_t k = 0; k < 3; ++k)
                    value += motion[k][row] * (double(afterFloats[first + k][c]) -
                                               (c == 3 ? motion[k][3] : 0.0));
                prior[first + row][c] = static_cast<float>(value);
            }
        }
        entry.Prepared = true;
        entry.HasSelected = true;
        entry.Selected = *selected;
        entry.MotionIndex = group.MotionIndex;
        entry.ModelViewMotionIndex = resolveModelViewMotion(prior, afterFloats, layout.ModelView.FirstUniform);
    }
}

// An unmatched draw of an actor, interpolated from its carried palette.
bool InterpolateCarriedVisualDraw(const Sm3dlPicaVulkanDrawPlan& current,
                                  const VisualFactoredPaletteSet& palettes, size_t drawIndex,
                                  float alpha, Sm3dlPicaVertexUniformState& vertexUniforms,
                                  VisualSampleMotionCache* motionCache = nullptr) {
    const auto& palette = palettes.Draws[drawIndex];
    const auto* carried = palettes.CarriedOf(palette);
    const auto* motion = palettes.MotionOf(palette);
    if (carried == nullptr || !palette.HasSelected || motion == nullptr) return false;
    const auto& layout = current.VertexShader.TemporalProgram->AffineLayout;
    const size_t mvFirst = layout.ModelView.FirstUniform;
    if (mvFirst + 3U > vertexUniforms.Floats.size()) return false;
    // ModelView (c4..c6) and Palette (c20..c49) are disjoint, and
    // InterpolatePicaFactoredUniformGroup does not write output on failure.
    if (palette.ModelViewMotionIndex == -2) return false;
    std::array<std::array<float, 4>, 3> savedModelView;
    std::memcpy(savedModelView.data(), &vertexUniforms.Floats[mvFirst], sizeof(savedModelView));
    bool mvOk = false;
    if (motionCache != nullptr && palette.ModelViewMotionIndex >= 0) {
        const auto& mvPrepared = palettes.Motions[static_cast<size_t>(palette.ModelViewMotionIndex)];
        mvOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroupPrepared(
            *carried, current.VertexShader.Uniforms.Floats, layout.ModelView, 1U, alpha,
            vertexUniforms.Floats, mvPrepared.Inverse, motionCache->ScrewFor(palette.ModelViewMotionIndex));
    } else {
        mvOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroup(
            *carried, current.VertexShader.Uniforms.Floats, layout.ModelView, 1U, alpha,
            vertexUniforms.Floats);
    }
    if (!mvOk) {
        return false;
    }
    bool palOk = false;
    if (motionCache != nullptr && palette.MotionIndex >= 0) {
        const auto& palPrepared = palettes.Motions[static_cast<size_t>(palette.MotionIndex)];
        palOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroupPrepared(
            *carried, current.VertexShader.Uniforms.Floats, layout.Palette, palette.Selected,
            alpha, vertexUniforms.Floats, palPrepared.Inverse, motionCache->ScrewFor(palette.MotionIndex));
    } else {
        palOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroup(
            *carried, current.VertexShader.Uniforms.Floats, layout.Palette, palette.Selected,
            alpha, vertexUniforms.Floats, motion);
    }
    if (!palOk) {
        std::memcpy(&vertexUniforms.Floats[mvFirst], savedModelView.data(), sizeof(savedModelView));
        return false;
    }
    return true;
}

namespace {

inline bool RowsEqual(const std::array<float, 4>& a,
                      const std::array<float, 4>& b) noexcept {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

[[gnu::always_inline]] inline bool Rows3Equal(
    const std::array<float, 4>* a,
    const std::array<float, 4>* b) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t eq0 = vceqq_f32(vld1q_f32(a[0].data()), vld1q_f32(b[0].data()));
    const uint32x4_t eq1 = vceqq_f32(vld1q_f32(a[1].data()), vld1q_f32(b[1].data()));
    const uint32x4_t eq2 = vceqq_f32(vld1q_f32(a[2].data()), vld1q_f32(b[2].data()));
    return vminvq_u32(vandq_u32(vandq_u32(eq0, eq1), eq2)) != 0U;
#elif defined(__SSE2__)
    const __m128 eq0 = _mm_cmpeq_ps(_mm_loadu_ps(a[0].data()), _mm_loadu_ps(b[0].data()));
    const __m128 eq1 = _mm_cmpeq_ps(_mm_loadu_ps(a[1].data()), _mm_loadu_ps(b[1].data()));
    const __m128 eq2 = _mm_cmpeq_ps(_mm_loadu_ps(a[2].data()), _mm_loadu_ps(b[2].data()));
    return _mm_movemask_ps(_mm_and_ps(_mm_and_ps(eq0, eq1), eq2)) == 0xF;
#else
    return RowsEqual(a[0], b[0]) && RowsEqual(a[1], b[1]) && RowsEqual(a[2], b[2]);
#endif
}

[[gnu::always_inline]] inline bool Matrix3x3RowsEqual(
    const std::array<float, 4>* a,
    const std::array<float, 4>* b) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t x0 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[0].data())),
                                    vld1q_u32(reinterpret_cast<const uint32_t*>(b[0].data())));
    const uint32x4_t x1 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[1].data())),
                                    vld1q_u32(reinterpret_cast<const uint32_t*>(b[1].data())));
    const uint32x4_t x2 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[2].data())),
                                    vld1q_u32(reinterpret_cast<const uint32_t*>(b[2].data())));
    const uint32x4_t any = vsetq_lane_u32(0U, vorrq_u32(vorrq_u32(x0, x1), x2), 3);
    return vmaxvq_u32(any) == 0U;
#elif defined(__SSE2__)
    const __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[0].data())),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[0].data())));
    const __m128i x1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[1].data())),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[1].data())));
    const __m128i x2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[2].data())),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[2].data())));
    const __m128i any = _mm_or_si128(_mm_or_si128(x0, x1), x2);
    const __m128i eq = _mm_cmpeq_epi32(any, _mm_setzero_si128());
    return (_mm_movemask_ps(_mm_castsi128_ps(eq)) & 7) == 7;
#else
    return std::memcmp(a[0].data(), b[0].data(), 12U) == 0 &&
           std::memcmp(a[1].data(), b[1].data(), 12U) == 0 &&
           std::memcmp(a[2].data(), b[2].data(), 12U) == 0;
#endif
}

[[gnu::always_inline]] inline bool HasZeroRow3x3(const std::array<float, 4>* rows) noexcept {
    const auto& b0 = rows[0];
    const auto& b1 = rows[1];
    const auto& b2 = rows[2];
    return (b0[0] == 0.0F && b0[1] == 0.0F && b0[2] == 0.0F) ||
           (b1[0] == 0.0F && b1[1] == 0.0F && b1[2] == 0.0F) ||
           (b2[0] == 0.0F && b2[1] == 0.0F && b2[2] == 0.0F);
}

[[gnu::always_inline]] inline bool Rows3AllPlain(const std::array<float, 4>* rows) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t expMask = vdupq_n_u32(0x7F800000U);
    const uint32x4_t expLimit = vdupq_n_u32((127U + 60U) << 23U);
    const uint32x4_t r0 = vreinterpretq_u32_f32(vld1q_f32(rows[0].data()));
    const uint32x4_t r1 = vreinterpretq_u32_f32(vld1q_f32(rows[1].data()));
    const uint32x4_t r2 = vreinterpretq_u32_f32(vld1q_f32(rows[2].data()));
    const uint32x4_t ok0 = vcltq_u32(vandq_u32(r0, expMask), expLimit);
    const uint32x4_t ok1 = vcltq_u32(vandq_u32(r1, expMask), expLimit);
    const uint32x4_t ok2 = vcltq_u32(vandq_u32(r2, expMask), expLimit);
    return vminvq_u32(vandq_u32(vandq_u32(ok0, ok1), ok2)) != 0U;
#elif defined(__SSE2__)
    const __m128i expMask = _mm_set1_epi32(0x7F800000);
    const __m128i expLimit = _mm_set1_epi32(static_cast<int>((127U + 60U) << 23U));
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[0].data()));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[1].data()));
    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[2].data()));
    const __m128i ok0 = _mm_cmplt_epi32(_mm_and_si128(r0, expMask), expLimit);
    const __m128i ok1 = _mm_cmplt_epi32(_mm_and_si128(r1, expMask), expLimit);
    const __m128i ok2 = _mm_cmplt_epi32(_mm_and_si128(r2, expMask), expLimit);
    return _mm_movemask_epi8(_mm_and_si128(_mm_and_si128(ok0, ok1), ok2)) == 0xFFFF;
#else
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!PlainFloat(rows[r][c])) return false;
        }
    }
    return true;
#endif
}

// Fast orthogonality check for an unchanged 3-row group (no sqrt or division).
bool HasRigidAxesFast(const std::array<float, 4>* rows, bool columns) noexcept {
    const auto& r0 = rows[0];
    const auto& r1 = rows[1];
    const auto& r2 = rows[2];
#if defined(__SSE2__)
    if (columns) {
        const __m128 v0 = _mm_loadu_ps(r0.data());
        const __m128 v1 = _mm_loadu_ps(r1.data());
        const __m128 v2 = _mm_loadu_ps(r2.data());
        const __m128 vn = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(v0, v0), _mm_mul_ps(v1, v1)),
            _mm_mul_ps(v2, v2));
        const float n0 = _mm_cvtss_f32(vn);
        const float n1 = _mm_cvtss_f32(_mm_shuffle_ps(vn, vn, _MM_SHUFFLE(1, 1, 1, 1)));
        const float n2 = _mm_cvtss_f32(_mm_movehl_ps(vn, vn));
        const float n3 = _mm_cvtss_f32(_mm_shuffle_ps(vn, vn, _MM_SHUFFLE(3, 3, 3, 3)));
        if (!((n0 + n1 + n2 + n3) < 1.0e36F)) return false;
        constexpr int kRot3 = _MM_SHUFFLE(3, 0, 2, 1);
        const __m128 vnRot1 = _mm_shuffle_ps(vn, vn, kRot3);
        const __m128 vnRot2 = _mm_shuffle_ps(vn, vn, _MM_SHUFFLE(3, 1, 0, 2));
        const float least = _mm_cvtss_f32(_mm_min_ss(vn, _mm_min_ss(vnRot1, vnRot2)));
        const float most = _mm_cvtss_f32(_mm_max_ss(vn, _mm_max_ss(vnRot1, vnRot2)));
        if (!(least > 1.0e-8F) || most > 16.0F * least) return false;
        const __m128 vd = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(v0, _mm_shuffle_ps(v0, v0, kRot3)),
                       _mm_mul_ps(v1, _mm_shuffle_ps(v1, v1, kRot3))),
            _mm_mul_ps(v2, _mm_shuffle_ps(v2, v2, kRot3)));
        const __m128 vsq = _mm_mul_ps(vd, vd);
        const __m128 vp = _mm_mul_ps(vn, vnRot1);
        return (_mm_movemask_ps(_mm_cmple_ps(vsq, _mm_mul_ps(_mm_set1_ps(1.0e-3F), vp))) & 7) == 7;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (columns) {
        const auto rot3 = [](float32x4_t v) noexcept -> float32x4_t {
            const float32x2_t lo = vget_low_f32(v);
            const float32x2_t hi = vget_high_f32(v);
            return vcombine_f32(vext_f32(lo, hi, 1),
                                vset_lane_f32(vget_lane_f32(lo, 0), hi, 0));
        };
        const float32x4_t v0 = vld1q_f32(r0.data());
        const float32x4_t v1 = vld1q_f32(r1.data());
        const float32x4_t v2 = vld1q_f32(r2.data());
        const float32x4_t vn = vfmaq_f32(vfmaq_f32(vmulq_f32(v0, v0), v1, v1), v2, v2);
        const float n0 = vgetq_lane_f32(vn, 0);
        const float n1 = vgetq_lane_f32(vn, 1);
        const float n2 = vgetq_lane_f32(vn, 2);
        const float n3 = vgetq_lane_f32(vn, 3);
        if (!((n0 + n1 + n2 + n3) < 1.0e36F)) return false;
        const float32x4_t vn3 = vsetq_lane_f32(n0, vn, 3);
        const float least = vminvq_f32(vn3);
        const float most = vmaxvq_f32(vn3);
        if (!(least > 1.0e-8F) || most > 16.0F * least) return false;
        const float32x4_t vd = vfmaq_f32(
            vfmaq_f32(vmulq_f32(v0, rot3(v0)), v1, rot3(v1)), v2, rot3(v2));
        const float32x4_t vsq = vmulq_f32(vd, vd);
        const float32x4_t vp = vmulq_f32(vn, rot3(vn));
        const uint32x4_t cmp = vcleq_f32(vsq, vmulq_n_f32(vp, 1.0e-3F));
        return vminvq_u32(vsetq_lane_u32(0xFFFFFFFFU, cmp, 3)) != 0U;
    }
#endif
    float a00, a01, a02, a10, a11, a12, a20, a21, a22;
    if (columns) {
        a00 = r0[0]; a01 = r1[0]; a02 = r2[0];
        a10 = r0[1]; a11 = r1[1]; a12 = r2[1];
        a20 = r0[2]; a21 = r1[2]; a22 = r2[2];
    } else {
        a00 = r0[0]; a01 = r0[1]; a02 = r0[2];
        a10 = r1[0]; a11 = r1[1]; a12 = r1[2];
        a20 = r2[0]; a21 = r2[1]; a22 = r2[2];
    }
    const float n0 = a00 * a00 + a01 * a01 + a02 * a02;
    const float n1 = a10 * a10 + a11 * a11 + a12 * a12;
    const float n2 = a20 * a20 + a21 * a21 + a22 * a22;
    const float tSq = r0[3] * r0[3] + r1[3] * r1[3] + r2[3] * r2[3];
    if (!((n0 + n1 + n2 + tSq) < 1.0e36F)) return false;
    const float least = std::min(n0, std::min(n1, n2));
    const float most = std::max(n0, std::max(n1, n2));
    if (!(least > 1.0e-8F) || most > 16.0F * least) return false;
    const float d01 = a00 * a10 + a01 * a11 + a02 * a12;
    const float d02 = a00 * a20 + a01 * a21 + a02 * a22;
    const float d12 = a10 * a20 + a11 * a21 + a12 * a22;
    return d01 * d01 <= 1.0e-3F * n0 * n1 &&
           d02 * d02 <= 1.0e-3F * n0 * n2 &&
           d12 * d12 <= 1.0e-3F * n1 * n2;
}

bool IsRigidTransform3x3(const std::array<float, 4>* rows) noexcept {
    return HasRigidAxesFast(rows, true) || HasRigidAxesFast(rows, false);
}

struct DecomposedRigid3x4 {
    float R[3][3];
    float Scale[3];
    float Translation[3];
    bool Reflected;
};

[[gnu::always_inline]] inline float SqrtPositiveFast(float x) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return vget_lane_f32(vsqrt_f32(vdup_n_f32(x)), 0);
#elif defined(__SSE2__)
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
#else
    return std::sqrt(x);
#endif
}

[[gnu::always_inline]] inline void SqrtAndRcp3Fast(
    float n0, float n1, float n2,
    float& s0, float& s1, float& s2,
    float& inv0, float& inv1, float& inv2) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vn = vsetq_lane_f32(
        1.0F, vsetq_lane_f32(n2, vsetq_lane_f32(n1, vdupq_n_f32(n0), 1), 2), 3);
    const float32x4_t vs = vsqrtq_f32(vn);
    const float32x4_t vinv = vdivq_f32(vdupq_n_f32(1.0F), vs);
    s0 = vgetq_lane_f32(vs, 0); s1 = vgetq_lane_f32(vs, 1); s2 = vgetq_lane_f32(vs, 2);
    inv0 = vgetq_lane_f32(vinv, 0); inv1 = vgetq_lane_f32(vinv, 1); inv2 = vgetq_lane_f32(vinv, 2);
#elif defined(__SSE2__)
    const __m128 vs = _mm_sqrt_ps(_mm_setr_ps(n0, n1, n2, 1.0F));
    const __m128 vinv = _mm_div_ps(_mm_set1_ps(1.0F), vs);
    s0 = _mm_cvtss_f32(vs);
    s1 = _mm_cvtss_f32(_mm_shuffle_ps(vs, vs, _MM_SHUFFLE(1, 1, 1, 1)));
    s2 = _mm_cvtss_f32(_mm_movehl_ps(vs, vs));
    inv0 = _mm_cvtss_f32(vinv);
    inv1 = _mm_cvtss_f32(_mm_shuffle_ps(vinv, vinv, _MM_SHUFFLE(1, 1, 1, 1)));
    inv2 = _mm_cvtss_f32(_mm_movehl_ps(vinv, vinv));
#else
    s0 = std::sqrt(n0);
    s1 = std::sqrt(n1);
    s2 = std::sqrt(n2);
    inv0 = 1.0F / s0;
    inv1 = 1.0F / s1;
    inv2 = 1.0F / s2;
#endif
}

[[gnu::noinline]] bool FinishLooseOrthogonalAxes(
    float x0, float x1, float x2,
    float& y0, float& y1, float& y2,
    float z0, float z1, float z2,
    float& u20, float& u21, float& u22) noexcept {
    // Gram-Schmidt projection onto proper SO(3) when axes are slightly loose.
    const float dot01 = x0 * y0 + x1 * y1 + x2 * y2;
    y0 -= dot01 * x0; y1 -= dot01 * x1; y2 -= dot01 * x2;
    const float len1 = SqrtPositiveFast(y0 * y0 + y1 * y1 + y2 * y2);
    if (!(len1 > 0.9F)) return false;
    const float invL1 = 1.0F / len1;
    y0 *= invL1; y1 *= invL1; y2 *= invL1;
    u20 = x1 * y2 - x2 * y1;
    u21 = x2 * y0 - x0 * y2;
    u22 = x0 * y1 - x1 * y0;
    return (u20 * z0 + u21 * z1 + u22 * z2) >= 0.9F;
}

// Single-pass rigid 3x4 decomposition for either column-scaled (R * diag(s))
// or row-scaled (diag(s) * R) orthogonal transforms (scale ratio <= 4x,
// orthogonality |cos| <= ~0.0316). Sets maxCosSqOut = 0 when |cos|^2 <= 1e-5
// so callers can skip testing the alternate axis convention on normal TRS bones.
template <bool Columns>
[[gnu::always_inline]] inline bool TryDecomposeRigid3x4(
    const std::array<float, 4>* rows,
    DecomposedRigid3x4& out, float& maxCosSqOut) noexcept {
    const auto& r0 = rows[0];
    const auto& r1 = rows[1];
    const auto& r2 = rows[2];
#if defined(__SSE2__)
    if constexpr (Columns) {
        const __m128 v0 = _mm_loadu_ps(r0.data());
        const __m128 v1 = _mm_loadu_ps(r1.data());
        const __m128 v2 = _mm_loadu_ps(r2.data());
        // vn = [n0, n1, n2, t0^2+t1^2+t2^2]
        const __m128 vn = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(v0, v0), _mm_mul_ps(v1, v1)),
            _mm_mul_ps(v2, v2));
        const float n0 = _mm_cvtss_f32(vn);
        const float n1 = _mm_cvtss_f32(_mm_shuffle_ps(vn, vn, _MM_SHUFFLE(1, 1, 1, 1)));
        const float n2 = _mm_cvtss_f32(_mm_movehl_ps(vn, vn));
        const float n3 = _mm_cvtss_f32(_mm_shuffle_ps(vn, vn, _MM_SHUFFLE(3, 3, 3, 3)));
        if (!((n0 + n1 + n2 + n3) < 1.0e36F)) [[unlikely]] return false;
        constexpr int kRot3 = _MM_SHUFFLE(3, 0, 2, 1);
        const __m128 vnRot1 = _mm_shuffle_ps(vn, vn, kRot3);
        const __m128 vnRot2 = _mm_shuffle_ps(vn, vn, _MM_SHUFFLE(3, 1, 0, 2));
        const float least = _mm_cvtss_f32(_mm_min_ss(vn, _mm_min_ss(vnRot1, vnRot2)));
        const float most = _mm_cvtss_f32(_mm_max_ss(vn, _mm_max_ss(vnRot1, vnRot2)));
        if (!(least > 1.0e-8F) || most > 16.0F * least) [[unlikely]] return false;

        // Shuffle (x, y, z, w) -> (y, z, x, w) so vd = [d01, d12, d02, tSq]
        // and vp = [n0*n1, n1*n2, n2*n0, tSq^2].
        const __m128 vd = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(v0, _mm_shuffle_ps(v0, v0, kRot3)),
                       _mm_mul_ps(v1, _mm_shuffle_ps(v1, v1, kRot3))),
            _mm_mul_ps(v2, _mm_shuffle_ps(v2, v2, kRot3)));
        const __m128 vsq = _mm_mul_ps(vd, vd);
        const __m128 vp = _mm_mul_ps(vn, vnRot1);
        if ((_mm_movemask_ps(_mm_cmple_ps(vsq, _mm_mul_ps(_mm_set1_ps(1.0e-3F), vp))) & 7) != 7) [[unlikely]] {
            return false;
        }
        const bool tight =
            (_mm_movemask_ps(_mm_cmple_ps(vsq, _mm_mul_ps(_mm_set1_ps(1.0e-5F), vp))) & 7) == 7;
        const __m128 vAbsDiff1 = _mm_andnot_ps(
            _mm_set1_ps(-0.0F), _mm_sub_ps(vn, _mm_set1_ps(1.0F)));
        const bool unitScale =
            (_mm_movemask_ps(_mm_cmple_ps(vAbsDiff1, _mm_set1_ps(1.0e-6F))) & 7) == 7;

        float x0, x1, x2, y0, y1, y2, z0, z1, z2;
        float s0, s1, s2;
        if (unitScale) [[likely]] {
            s0 = 1.0F; s1 = 1.0F; s2 = 1.0F;
            x0 = r0[0]; x1 = r1[0]; x2 = r2[0];
            y0 = r0[1]; y1 = r1[1]; y2 = r2[1];
            z0 = r0[2]; z1 = r1[2]; z2 = r2[2];
        } else {
            const __m128 vs = _mm_sqrt_ps(vn);
            const __m128 vinv = _mm_div_ps(_mm_set1_ps(1.0F), vs);
            const __m128 vu0 = _mm_mul_ps(v0, vinv);
            const __m128 vu1 = _mm_mul_ps(v1, vinv);
            const __m128 vu2 = _mm_mul_ps(v2, vinv);
            s0 = _mm_cvtss_f32(vs);
            s1 = _mm_cvtss_f32(_mm_shuffle_ps(vs, vs, _MM_SHUFFLE(1, 1, 1, 1)));
            s2 = _mm_cvtss_f32(_mm_movehl_ps(vs, vs));
            x0 = _mm_cvtss_f32(vu0);
            y0 = _mm_cvtss_f32(_mm_shuffle_ps(vu0, vu0, _MM_SHUFFLE(1, 1, 1, 1)));
            z0 = _mm_cvtss_f32(_mm_movehl_ps(vu0, vu0));
            x1 = _mm_cvtss_f32(vu1);
            y1 = _mm_cvtss_f32(_mm_shuffle_ps(vu1, vu1, _MM_SHUFFLE(1, 1, 1, 1)));
            z1 = _mm_cvtss_f32(_mm_movehl_ps(vu1, vu1));
            x2 = _mm_cvtss_f32(vu2);
            y2 = _mm_cvtss_f32(_mm_shuffle_ps(vu2, vu2, _MM_SHUFFLE(1, 1, 1, 1)));
            z2 = _mm_cvtss_f32(_mm_movehl_ps(vu2, vu2));
        }

        float u20 = x1 * y2 - x2 * y1;
        float u21 = x2 * y0 - x0 * y2;
        float u22 = x0 * y1 - x1 * y0;
        const float det = u20 * z0 + u21 * z1 + u22 * z2;
        if (std::fabs(det) < 0.9F) [[unlikely]] return false;
        out.Reflected = det < 0.0F;
        if (out.Reflected) [[unlikely]] {
            s2 = -s2;
            z0 = -z0; z1 = -z1; z2 = -z2;
        }
        if (!tight) [[unlikely]] {
            const __m128 vr = _mm_div_ps(vsq, vp);
            const __m128 vr1 = _mm_shuffle_ps(vr, vr, _MM_SHUFFLE(1, 1, 1, 1));
            const __m128 vr2 = _mm_movehl_ps(vr, vr);
            maxCosSqOut = _mm_cvtss_f32(_mm_max_ss(vr, _mm_max_ss(vr1, vr2)));
            if (!FinishLooseOrthogonalAxes(x0, x1, x2, y0, y1, y2, z0, z1, z2, u20, u21, u22)) {
                return false;
            }
        } else {
            maxCosSqOut = 0.0F;
        }
        out.R[0][0] = x0; out.R[0][1] = y0; out.R[0][2] = u20;
        out.R[1][0] = x1; out.R[1][1] = y1; out.R[1][2] = u21;
        out.R[2][0] = x2; out.R[2][1] = y2; out.R[2][2] = u22;
        out.Scale[0] = s0; out.Scale[1] = s1; out.Scale[2] = s2;
        out.Translation[0] = r0[3]; out.Translation[1] = r1[3]; out.Translation[2] = r2[3];
        return true;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if constexpr (Columns) {
        const auto rot3 = [](float32x4_t v) noexcept -> float32x4_t {
            const float32x2_t lo = vget_low_f32(v);
            const float32x2_t hi = vget_high_f32(v);
            return vcombine_f32(vext_f32(lo, hi, 1),
                                vset_lane_f32(vget_lane_f32(lo, 0), hi, 0));
        };
        const auto all3 = [](uint32x4_t cmp) noexcept -> bool {
            return vminvq_u32(vsetq_lane_u32(0xFFFFFFFFU, cmp, 3)) != 0U;
        };
        const float32x4_t v0 = vld1q_f32(r0.data());
        const float32x4_t v1 = vld1q_f32(r1.data());
        const float32x4_t v2 = vld1q_f32(r2.data());
        const float32x4_t vn = vfmaq_f32(vfmaq_f32(vmulq_f32(v0, v0), v1, v1), v2, v2);
        const float n0 = vgetq_lane_f32(vn, 0);
        const float n1 = vgetq_lane_f32(vn, 1);
        const float n2 = vgetq_lane_f32(vn, 2);
        const float n3 = vgetq_lane_f32(vn, 3);
        if (!((n0 + n1 + n2 + n3) < 1.0e36F)) [[unlikely]] return false;
        const float32x4_t vn3 = vsetq_lane_f32(n0, vn, 3);
        const float least = vminvq_f32(vn3);
        const float most = vmaxvq_f32(vn3);
        if (!(least > 1.0e-8F) || most > 16.0F * least) [[unlikely]] return false;

        const float32x4_t vd = vfmaq_f32(
            vfmaq_f32(vmulq_f32(v0, rot3(v0)), v1, rot3(v1)), v2, rot3(v2));
        const float32x4_t vsq = vmulq_f32(vd, vd);
        const float32x4_t vp = vmulq_f32(vn, rot3(vn));
        if (!all3(vcleq_f32(vsq, vmulq_n_f32(vp, 1.0e-3F)))) [[unlikely]] return false;
        const bool tight = all3(vcleq_f32(vsq, vmulq_n_f32(vp, 1.0e-5F)));
        const bool unitScale = all3(
            vcleq_f32(vabdq_f32(vn, vdupq_n_f32(1.0F)), vdupq_n_f32(1.0e-6F)));

        float x0, x1, x2, y0, y1, y2, z0, z1, z2;
        float s0, s1, s2;
        if (unitScale) [[likely]] {
            s0 = 1.0F; s1 = 1.0F; s2 = 1.0F;
            x0 = r0[0]; x1 = r1[0]; x2 = r2[0];
            y0 = r0[1]; y1 = r1[1]; y2 = r2[1];
            z0 = r0[2]; z1 = r1[2]; z2 = r2[2];
        } else {
            const float32x4_t vs = vsqrtq_f32(vn);
            const float32x4_t vinv = vdivq_f32(vdupq_n_f32(1.0F), vs);
            const float32x4_t vu0 = vmulq_f32(v0, vinv);
            const float32x4_t vu1 = vmulq_f32(v1, vinv);
            const float32x4_t vu2 = vmulq_f32(v2, vinv);
            s0 = vgetq_lane_f32(vs, 0); s1 = vgetq_lane_f32(vs, 1); s2 = vgetq_lane_f32(vs, 2);
            x0 = vgetq_lane_f32(vu0, 0); y0 = vgetq_lane_f32(vu0, 1); z0 = vgetq_lane_f32(vu0, 2);
            x1 = vgetq_lane_f32(vu1, 0); y1 = vgetq_lane_f32(vu1, 1); z1 = vgetq_lane_f32(vu1, 2);
            x2 = vgetq_lane_f32(vu2, 0); y2 = vgetq_lane_f32(vu2, 1); z2 = vgetq_lane_f32(vu2, 2);
        }

        float u20 = x1 * y2 - x2 * y1;
        float u21 = x2 * y0 - x0 * y2;
        float u22 = x0 * y1 - x1 * y0;
        const float det = u20 * z0 + u21 * z1 + u22 * z2;
        if (std::fabs(det) < 0.9F) [[unlikely]] return false;
        out.Reflected = det < 0.0F;
        if (out.Reflected) [[unlikely]] {
            s2 = -s2;
            z0 = -z0; z1 = -z1; z2 = -z2;
        }
        if (!tight) [[unlikely]] {
            const float32x4_t vr = vdivq_f32(vsq, vp);
            maxCosSqOut = vmaxvq_f32(vsetq_lane_f32(vgetq_lane_f32(vr, 0), vr, 3));
            if (!FinishLooseOrthogonalAxes(x0, x1, x2, y0, y1, y2, z0, z1, z2, u20, u21, u22)) {
                return false;
            }
        } else {
            maxCosSqOut = 0.0F;
        }
        out.R[0][0] = x0; out.R[0][1] = y0; out.R[0][2] = u20;
        out.R[1][0] = x1; out.R[1][1] = y1; out.R[1][2] = u21;
        out.R[2][0] = x2; out.R[2][1] = y2; out.R[2][2] = u22;
        out.Scale[0] = s0; out.Scale[1] = s1; out.Scale[2] = s2;
        out.Translation[0] = r0[3]; out.Translation[1] = r1[3]; out.Translation[2] = r2[3];
        return true;
    }
#endif
    float x0, x1, x2, y0, y1, y2, z0, z1, z2;
    if constexpr (Columns) {
        x0 = r0[0]; x1 = r1[0]; x2 = r2[0];
        y0 = r0[1]; y1 = r1[1]; y2 = r2[1];
        z0 = r0[2]; z1 = r1[2]; z2 = r2[2];
    } else {
        x0 = r0[0]; x1 = r0[1]; x2 = r0[2];
        y0 = r1[0]; y1 = r1[1]; y2 = r1[2];
        z0 = r2[0]; z1 = r2[1]; z2 = r2[2];
    }
    const float n0 = x0 * x0 + x1 * x1 + x2 * x2;
    const float n1 = y0 * y0 + y1 * y1 + y2 * y2;
    const float n2 = z0 * z0 + z1 * z1 + z2 * z2;
    const float t0 = r0[3], t1 = r1[3], t2 = r2[3];
    if (!((n0 + n1 + n2 + t0 * t0 + t1 * t1 + t2 * t2) < 1.0e36F)) [[unlikely]] return false;
    const float least = std::min(n0, std::min(n1, n2));
    const float most = std::max(n0, std::max(n1, n2));
    if (!(least > 1.0e-8F) || most > 16.0F * least) [[unlikely]] return false;

    const float d01 = x0 * y0 + x1 * y1 + x2 * y2;
    const float d02 = x0 * z0 + x1 * z1 + x2 * z2;
    const float d12 = y0 * z0 + y1 * z1 + y2 * z2;
    const float p01 = n0 * n1;
    const float p02 = n0 * n2;
    const float p12 = n1 * n2;
    const float sq01 = d01 * d01;
    const float sq02 = d02 * d02;
    const float sq12 = d12 * d12;
    if (!(sq01 <= 1.0e-3F * p01 && sq02 <= 1.0e-3F * p02 &&
          sq12 <= 1.0e-3F * p12)) [[unlikely]] {
        return false;
    }

    const bool tight = sq01 <= 1.0e-5F * p01 && sq02 <= 1.0e-5F * p02 &&
                       sq12 <= 1.0e-5F * p12;
    maxCosSqOut = tight ? 0.0F : std::max(sq01 / p01, std::max(sq02 / p02, sq12 / p12));

    float s0, s1, s2, inv0, inv1, inv2;
    SqrtAndRcp3Fast(n0, n1, n2, s0, s1, s2, inv0, inv1, inv2);
    x0 *= inv0; x1 *= inv0; x2 *= inv0;
    y0 *= inv1; y1 *= inv1; y2 *= inv1;
    z0 *= inv2; z1 *= inv2; z2 *= inv2;

    float u20 = x1 * y2 - x2 * y1;
    float u21 = x2 * y0 - x0 * y2;
    float u22 = x0 * y1 - x1 * y0;
    const float det = u20 * z0 + u21 * z1 + u22 * z2;
    if (std::fabs(det) < 0.9F) [[unlikely]] return false;
    out.Reflected = det < 0.0F;
    if (out.Reflected) [[unlikely]] {
        s2 = -s2;
        z0 = -z0; z1 = -z1; z2 = -z2;
    }
    if (!tight) [[unlikely]] {
        if (!FinishLooseOrthogonalAxes(x0, x1, x2, y0, y1, y2, z0, z1, z2, u20, u21, u22)) {
            return false;
        }
    }
    z0 = u20; z1 = u21; z2 = u22;

    if constexpr (Columns) {
        out.R[0][0] = x0; out.R[0][1] = y0; out.R[0][2] = z0;
        out.R[1][0] = x1; out.R[1][1] = y1; out.R[1][2] = z1;
        out.R[2][0] = x2; out.R[2][1] = y2; out.R[2][2] = z2;
    } else {
        out.R[0][0] = x0; out.R[0][1] = x1; out.R[0][2] = x2;
        out.R[1][0] = y0; out.R[1][1] = y1; out.R[1][2] = y2;
        out.R[2][0] = z0; out.R[2][1] = z1; out.R[2][2] = z2;
    }
    out.Scale[0] = s0; out.Scale[1] = s1; out.Scale[2] = s2;
    out.Translation[0] = t0; out.Translation[1] = t1; out.Translation[2] = t2;
    return true;
}

[[gnu::always_inline]] inline void MatrixToQuaternion(
    const float r[3][3], float& qx, float& qy, float& qz, float& qw) noexcept {
    const float trace = r[0][0] + r[1][1] + r[2][2];
    if (trace > 0.0F) {
        const float s = 2.0F * SqrtPositiveFast(1.0F + trace);
        const float invS = 1.0F / s;
        qx = (r[2][1] - r[1][2]) * invS;
        qy = (r[0][2] - r[2][0]) * invS;
        qz = (r[1][0] - r[0][1]) * invS;
        qw = 0.25F * s;
        return;
    }
    if (r[0][0] >= r[1][1] && r[0][0] >= r[2][2]) {
        const float s = 2.0F * SqrtPositiveFast(std::max(1.0e-12F, 1.0F + r[0][0] - r[1][1] - r[2][2]));
        const float invS = 1.0F / s;
        qx = 0.25F * s;
        qy = (r[1][0] + r[0][1]) * invS;
        qz = (r[2][0] + r[0][2]) * invS;
        qw = (r[2][1] - r[1][2]) * invS;
        return;
    }
    if (r[1][1] >= r[2][2]) {
        const float s = 2.0F * SqrtPositiveFast(std::max(1.0e-12F, 1.0F + r[1][1] - r[0][0] - r[2][2]));
        const float invS = 1.0F / s;
        qx = (r[0][1] + r[1][0]) * invS;
        qy = 0.25F * s;
        qz = (r[2][1] + r[1][2]) * invS;
        qw = (r[0][2] - r[2][0]) * invS;
        return;
    }
    const float s = 2.0F * SqrtPositiveFast(std::max(1.0e-12F, 1.0F + r[2][2] - r[0][0] - r[1][1]));
    const float invS = 1.0F / s;
    qx = (r[0][2] + r[2][0]) * invS;
    qy = (r[1][2] + r[2][1]) * invS;
    qz = 0.25F * s;
    qw = (r[1][0] - r[0][1]) * invS;
}

[[gnu::noinline]] void SlerpGeneralWeights(
    float dot, float t, float oneMinusT, float& wa, float& wb) noexcept {
    const float phi = std::acos(std::clamp(dot, -1.0F, 1.0F));
    const float invSin = 1.0F / std::sin(phi);
    wa = std::sin(oneMinusT * phi) * invSin;
    wb = std::sin(t * phi) * invSin;
}

[[gnu::always_inline]] inline bool SlerpUnitQuaternionsToMatrix(
    const float qa[4], const float qbIn[4], float t, float oneMinusT,
    float& r00, float& r01, float& r02,
    float& r10, float& r11, float& r12,
    float& r20, float& r21, float& r22,
    float* absQuatDotOut = nullptr) noexcept {
    const float qax = qa[0], qay = qa[1], qaz = qa[2], qaw = qa[3];
    float qbx = qbIn[0], qby = qbIn[1], qbz = qbIn[2], qbw = qbIn[3];
    float dot = qax * qbx + qay * qby + qaz * qbz + qaw * qbw;
    if (dot < 0.0F) {
        dot = -dot;
        qbx = -qbx; qby = -qby; qbz = -qbz; qbw = -qbw;
    }
    if (absQuatDotOut != nullptr) {
        *absQuatDotOut = dot;
    }
    float qx, qy, qz, qw;
    if (t == 0.5F) [[likely]] {
        // Exact midpoint slerp on unit quaternions with dot >= 0:
        // sin(phi/2)/sin(phi) * (qa + qb) == (qa + qb) / |qa + qb|.
        qx = qax + qbx;
        qy = qay + qby;
        qz = qaz + qbz;
        qw = qaw + qbw;
    } else if (dot > 0.99995F) {
        qx = oneMinusT * qax + t * qbx;
        qy = oneMinusT * qay + t * qby;
        qz = oneMinusT * qaz + t * qbz;
        qw = oneMinusT * qaw + t * qbw;
    } else {
        float wa, wb;
        SlerpGeneralWeights(dot, t, oneMinusT, wa, wb);
        qx = wa * qax + wb * qbx;
        qy = wa * qay + wb * qby;
        qz = wa * qaz + wb * qbz;
        qw = wa * qaw + wb * qbw;
    }
    const float qNormSq = qx * qx + qy * qy + qz * qz + qw * qw;
    if (!(qNormSq > 1.0e-12F)) [[unlikely]] return false;
    const float invQ = 1.0F / SqrtPositiveFast(qNormSq);
    qx *= invQ; qy *= invQ; qz *= invQ; qw *= invQ;

    const float xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const float xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const float wx = qw * qx, wy = qw * qy, wz = qw * qz;
    r00 = 1.0F - 2.0F * (yy + zz); r01 = 2.0F * (xy - wz); r02 = 2.0F * (xz + wy);
    r10 = 2.0F * (xy + wz); r11 = 1.0F - 2.0F * (xx + zz); r12 = 2.0F * (yz - wx);
    r20 = 2.0F * (xz - wy); r21 = 2.0F * (yz + wx); r22 = 1.0F - 2.0F * (xx + yy);
    return true;
}

template <bool UseColumns>
[[gnu::always_inline]] inline bool BlendQuatScaleRigid3x4(
    const float qa[4], const float scaleA[3], const float transA[3], bool reflA,
    const float qb[4], const float scaleB[3], const float transB[3], bool reflB,
    float alpha, std::array<float, 4>* output,
    float* absQuatDotOut = nullptr) noexcept {
    if (reflA != reflB) [[unlikely]] return false;

    const float t = alpha;
    const float oneMinusT = 1.0F - t;
    const float sc0 = oneMinusT * scaleA[0] + t * scaleB[0];
    const float sc1 = oneMinusT * scaleA[1] + t * scaleB[1];
    const float sc2 = oneMinusT * scaleA[2] + t * scaleB[2];
    // Lead extrapolation must not flip an axis through zero.
    if (t > 1.0F && (sc0 * scaleB[0] <= 0.0F || sc1 * scaleB[1] <= 0.0F ||
                     sc2 * scaleB[2] <= 0.0F)) [[unlikely]] {
        return false;
    }

    float r00, r01, r02, r10, r11, r12, r20, r21, r22;
    if (!SlerpUnitQuaternionsToMatrix(qa, qb, t, oneMinusT,
                                      r00, r01, r02, r10, r11, r12, r20, r21, r22,
                                      absQuatDotOut)) [[unlikely]] {
        return false;
    }

    auto& out0 = output[0];
    auto& out1 = output[1];
    auto& out2 = output[2];
    if constexpr (UseColumns) {
        out0[0] = r00 * sc0;
        out0[1] = r01 * sc1;
        out0[2] = r02 * sc2;
        out0[3] = oneMinusT * transA[0] + t * transB[0];
        out1[0] = r10 * sc0;
        out1[1] = r11 * sc1;
        out1[2] = r12 * sc2;
        out1[3] = oneMinusT * transA[1] + t * transB[1];
        out2[0] = r20 * sc0;
        out2[1] = r21 * sc1;
        out2[2] = r22 * sc2;
        out2[3] = oneMinusT * transA[2] + t * transB[2];
    } else {
        out0[0] = r00 * sc0;
        out0[1] = r01 * sc0;
        out0[2] = r02 * sc0;
        out0[3] = oneMinusT * transA[0] + t * transB[0];
        out1[0] = r10 * sc1;
        out1[1] = r11 * sc1;
        out1[2] = r12 * sc1;
        out1[3] = oneMinusT * transA[1] + t * transB[1];
        out2[0] = r20 * sc2;
        out2[1] = r21 * sc2;
        out2[2] = r22 * sc2;
        out2[3] = oneMinusT * transA[2] + t * transB[2];
    }
    return true;
}

template <bool UseColumns>
[[gnu::always_inline]] inline bool BlendDecomposedRigid3x4(
    const DecomposedRigid3x4& a, const DecomposedRigid3x4& b,
    float alpha, std::array<float, 4>* output,
    float* absQuatDotOut = nullptr) noexcept {
    float qa[4], qb[4];
    MatrixToQuaternion(a.R, qa[0], qa[1], qa[2], qa[3]);
    MatrixToQuaternion(b.R, qb[0], qb[1], qb[2], qb[3]);
    return BlendQuatScaleRigid3x4<UseColumns>(
        qa, a.Scale, a.Translation, a.Reflected,
        qb, b.Scale, b.Translation, b.Reflected,
        alpha, output, absQuatDotOut);
}

[[gnu::noinline]] bool InterpolateRigidTransform3x4Fallback(
    const std::array<float, 4>* before,
    const std::array<float, 4>* after,
    float alpha, bool colOk,
    std::array<float, 4>* output,
    float* absQuatDotOut = nullptr) noexcept {
    DecomposedRigid3x4 rowA, rowB;
    float rowCosA = 1.0F, rowCosB = 1.0F;
    const bool rowOk = TryDecomposeRigid3x4<false>(before, rowA, rowCosA) &&
                       TryDecomposeRigid3x4<false>(after, rowB, rowCosB);
    if (!colOk && !rowOk) return false;
    if (!colOk) {
        return BlendDecomposedRigid3x4<false>(rowA, rowB, alpha, output, absQuatDotOut);
    }
    DecomposedRigid3x4 colA, colB;
    float colCosA = 1.0F, colCosB = 1.0F;
    const bool colReOk = TryDecomposeRigid3x4<true>(before, colA, colCosA) &&
                         TryDecomposeRigid3x4<true>(after, colB, colCosB);
    if (rowOk && (!colReOk || std::max(rowCosA, rowCosB) < std::max(colCosA, colCosB))) {
        return BlendDecomposedRigid3x4<false>(rowA, rowB, alpha, output, absQuatDotOut);
    }
    return colReOk && BlendDecomposedRigid3x4<true>(colA, colB, alpha, output, absQuatDotOut);
}

// Polar decomposition M = R * S (R in SO(3), S symmetric 3x3) for non-rigid
// skeletal palette bones (e.g. non-uniform parent scale composed with child
// rotation, which shears the combined 3x3 bone matrix). Higham Frobenius-scaled
// Newton iteration in double precision converges in 3-6 iterations.
struct DecomposedPolar3x4 {
    float R[3][3];
    float S[3][3];
    float Translation[3];
    bool Reflected;
};

[[gnu::noinline]] bool TryDecomposePolar3x4(
    const std::array<float, 4>* rows,
    DecomposedPolar3x4& out) noexcept {
    const auto& r0 = rows[0];
    const auto& r1 = rows[1];
    const auto& r2 = rows[2];
    const double m[3][3] = {
        {static_cast<double>(r0[0]), static_cast<double>(r0[1]), static_cast<double>(r0[2])},
        {static_cast<double>(r1[0]), static_cast<double>(r1[1]), static_cast<double>(r1[2])},
        {static_cast<double>(r2[0]), static_cast<double>(r2[1]), static_cast<double>(r2[2])},
    };
    const double t0 = static_cast<double>(r0[3]);
    const double t1 = static_cast<double>(r1[3]);
    const double t2 = static_cast<double>(r2[3]);
    double frobSq = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) frobSq += m[i][j] * m[i][j];
    }
    const double totalSq = frobSq + t0 * t0 + t1 * t1 + t2 * t2;
    if (!(totalSq < 1.0e36) || !(frobSq > 1.0e-8)) return false;

    const double det =
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const double rms = std::sqrt(frobSq / 3.0);
    if (!(std::fabs(det) > 1.0e-4 * rms * rms * rms)) return false;

    out.Reflected = det < 0.0;
    const double sign = out.Reflected ? -1.0 : 1.0;
    double x[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) x[i][j] = sign * m[i][j];
    }

    for (int iter = 0; iter < 16; ++iter) {
        double c[3][3];
        c[0][0] =  (x[1][1] * x[2][2] - x[1][2] * x[2][1]);
        c[0][1] =  (x[1][2] * x[2][0] - x[1][0] * x[2][2]);
        c[0][2] =  (x[1][0] * x[2][1] - x[1][1] * x[2][0]);
        c[1][0] =  (x[0][2] * x[2][1] - x[0][1] * x[2][2]);
        c[1][1] =  (x[0][0] * x[2][2] - x[0][2] * x[2][0]);
        c[1][2] =  (x[0][1] * x[2][0] - x[0][0] * x[2][1]);
        c[2][0] =  (x[0][1] * x[1][2] - x[0][2] * x[1][1]);
        c[2][1] =  (x[0][2] * x[1][0] - x[0][0] * x[1][2]);
        c[2][2] =  (x[0][0] * x[1][1] - x[0][1] * x[1][0]);
        const double detX = x[0][0] * c[0][0] + x[0][1] * c[0][1] + x[0][2] * c[0][2];
        if (!(detX > 1.0e-18)) return false;
        const double invDet = 1.0 / detX;
        double normX2 = 0.0;
        double normInvT2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                normX2 += x[i][j] * x[i][j];
                const double invT = c[i][j] * invDet;
                normInvT2 += invT * invT;
            }
        }
        if (!(normX2 > 0.0) || !(normInvT2 > 0.0)) return false;
        const double gamma = std::sqrt(std::sqrt(normInvT2 / normX2));
        if (!(gamma > 1.0e-9 && gamma < 1.0e9)) return false;
        const double invGamma = 1.0 / gamma;
        double maxDiff = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double next = 0.5 * (gamma * x[i][j] + invGamma * (c[i][j] * invDet));
                maxDiff = std::max(maxDiff, std::fabs(next - x[i][j]));
                x[i][j] = next;
            }
        }
        if (maxDiff < 1.0e-6) break;
    }

    // Verify convergence to SO(3) (symmetric Gram matrix) and orthonormalize columns.
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            const double dot = x[0][i] * x[0][j] + x[1][i] * x[1][j] + x[2][i] * x[2][j];
            if (std::fabs(dot - (i == j ? 1.0 : 0.0)) > 1.0e-3) return false;
        }
    }
    const double detQ =
        x[0][0] * (x[1][1] * x[2][2] - x[1][2] * x[2][1]) -
        x[0][1] * (x[1][0] * x[2][2] - x[1][2] * x[2][0]) +
        x[0][2] * (x[1][0] * x[2][1] - x[1][1] * x[2][0]);
    if (!(detQ > 0.99)) return false;

    const double len0 = std::sqrt(x[0][0] * x[0][0] + x[1][0] * x[1][0] + x[2][0] * x[2][0]);
    if (!(len0 > 0.9)) return false;
    double c0[3] = {x[0][0] / len0, x[1][0] / len0, x[2][0] / len0};
    const double dot01 = c0[0] * x[0][1] + c0[1] * x[1][1] + c0[2] * x[2][1];
    double c1[3] = {x[0][1] - dot01 * c0[0], x[1][1] - dot01 * c0[1], x[2][1] - dot01 * c0[2]};
    const double len1 = std::sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    if (!(len1 > 0.9)) return false;
    c1[0] /= len1; c1[1] /= len1; c1[2] /= len1;
    const double c2[3] = {
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    };
    const double q[3][3] = {
        {c0[0], c1[0], c2[0]},
        {c0[1], c1[1], c2[1]},
        {c0[2], c1[2], c2[2]},
    };

    // S = sym(Q^T * M), keeping original sign when Reflected is true.
    double p[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            p[i][j] = q[0][i] * m[0][j] + q[1][i] * m[1][j] + q[2][i] * m[2][j];
        }
    }
    double s[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            s[i][j] = 0.5 * (p[i][j] + p[j][i]);
        }
    }
    double maxErr = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double recon = q[i][0] * s[0][j] + q[i][1] * s[1][j] + q[i][2] * s[2][j];
            maxErr = std::max(maxErr, std::fabs(recon - m[i][j]));
        }
    }
    if (!(maxErr <= 2.0e-3 * rms)) return false;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out.R[i][j] = static_cast<float>(q[i][j]);
            out.S[i][j] = static_cast<float>(s[i][j]);
        }
    }
    out.Translation[0] = r0[3];
    out.Translation[1] = r1[3];
    out.Translation[2] = r2[3];
    return true;
}

// Dedicated per-thread 2-way LRU cache of 3x3 polar decompositions keyed by
// the 3x3's exact 36 bytes (B37). Rigid transforms bypass this cache entirely
// and decompose inline in ~25 SIMD ops with zero memory traffic, so rigid
// bones never pollute or evict expensive Higham-Newton polar entries.
// Precomputing Q[4] eliminates MatrixToQuaternion on every polar hit and avoids
// copying DecomposedPolar3x4 structs out of the cache.
struct CachedPolar3x3Entry {
    uint32_t Key[9]{};
    uint8_t Status = 0U;  // 0=Empty, 1=Valid, 2=Invalid
    uint8_t Reflected = 0U;
    uint8_t Pad[2]{};
    double FrobSq = 0.0;
    float Q[4]{};
    float S[3][3]{};
};

struct Polar3x3CacheSet {
    CachedPolar3x3Entry Ways[2]{};
    uint8_t NextEvict = 0U;
};

struct Polar3x3CacheTable {
    static constexpr size_t kSets = 512U;
    std::array<Polar3x3CacheSet, kSets> Sets{};
};

[[gnu::always_inline]] inline void LoadMatrix3x3Bits(
    const std::array<float, 4>* rows, uint32_t out[9]) noexcept {
    std::memcpy(out + 0U, rows[0].data(), 12U);
    std::memcpy(out + 3U, rows[1].data(), 12U);
    std::memcpy(out + 6U, rows[2].data(), 12U);
}

[[gnu::always_inline]] inline bool Matrix3x3BitsEqual(
    const uint32_t a[9], const uint32_t b[9]) noexcept {
    uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
    std::memcpy(&a0, a + 0U, 8U); std::memcpy(&b0, b + 0U, 8U);
    std::memcpy(&a1, a + 2U, 8U); std::memcpy(&b1, b + 2U, 8U);
    std::memcpy(&a2, a + 4U, 8U); std::memcpy(&b2, b + 4U, 8U);
    std::memcpy(&a3, a + 6U, 8U); std::memcpy(&b3, b + 6U, 8U);
    return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3) |
            static_cast<uint64_t>(a[8] ^ b[8])) == 0U;
}

[[gnu::always_inline]] inline uint64_t HashMatrix3x3Bits(const uint32_t k[9]) noexcept {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, k + 0U, 8U);
    std::memcpy(&w1, k + 2U, 8U);
    std::memcpy(&w2, k + 4U, 8U);
    std::memcpy(&w3, k + 6U, 8U);
    uint64_t h0 = (w0 ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
    uint64_t h1 = (w1 ^ 0x94d049bb133111ebULL) * 0x94d049bb133111ebULL;
    h0 ^= (w2 * 0x9e3779b97f4a7c15ULL);
    h1 ^= ((w3 ^ (static_cast<uint64_t>(k[8]) << 32U)) * 0xbf58476d1ce4e5b9ULL);
    const uint64_t h = (h0 ^ (h1 >> 17U)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 32U);
}

[[gnu::always_inline]] inline bool TranslationWithinFrobBoundDouble(
    const CachedPolar3x3Entry& entry, const std::array<float, 4>* rows) noexcept {
    const double t0 = static_cast<double>(rows[0][3]);
    const double t1 = static_cast<double>(rows[1][3]);
    const double t2 = static_cast<double>(rows[2][3]);
    return (entry.FrobSq + t0 * t0 + t1 * t1 + t2 * t2) < 1.0e36;
}

[[gnu::noinline]] void PopulatePolar3x3Entry(
    CachedPolar3x3Entry& entry,
    const std::array<float, 4>* rows,
    const uint32_t bits[9]) noexcept {
    std::memcpy(entry.Key, bits, sizeof(entry.Key));
    const std::array<float, 4> m3x3[3] = {
        {rows[0][0], rows[0][1], rows[0][2], 0.0F},
        {rows[1][0], rows[1][1], rows[1][2], 0.0F},
        {rows[2][0], rows[2][1], rows[2][2], 0.0F},
    };
    double frobSq = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double v = static_cast<double>(m3x3[i][j]);
            frobSq += v * v;
        }
    }
    entry.FrobSq = frobSq;
    DecomposedPolar3x4 polar{};
    if (TryDecomposePolar3x4(m3x3, polar)) {
        entry.Status = 1U;
        entry.Reflected = polar.Reflected ? 1U : 0U;
        MatrixToQuaternion(polar.R, entry.Q[0], entry.Q[1], entry.Q[2], entry.Q[3]);
        std::memcpy(entry.S, polar.S, sizeof(entry.S));
    } else {
        entry.Status = 2U;
        entry.Reflected = 0U;
    }
}

[[gnu::always_inline]] inline const CachedPolar3x3Entry& LookupPolar3x3Cached(
    const std::array<float, 4>* rows,
    const CachedPolar3x3Entry* pinned = nullptr) noexcept {
    thread_local std::unique_ptr<Polar3x3CacheTable> table;
    if (!table) [[unlikely]] table = std::make_unique<Polar3x3CacheTable>();
    uint32_t bits[9];
    LoadMatrix3x3Bits(rows, bits);
    const size_t setIdx = static_cast<size_t>(HashMatrix3x3Bits(bits) & (Polar3x3CacheTable::kSets - 1U));
    Polar3x3CacheSet& set = table->Sets[setIdx];
    for (uint8_t way = 0U; way < 2U; ++way) {
        CachedPolar3x3Entry& entry = set.Ways[way];
        if (entry.Status != 0U && Matrix3x3BitsEqual(entry.Key, bits)) {
            set.NextEvict = way ^ 1U;
            return entry;
        }
    }
    uint8_t victim = (set.Ways[0].Status == 0U)
                         ? 0U
                         : ((set.Ways[1].Status == 0U) ? 1U : set.NextEvict);
    if (&set.Ways[victim] == pinned) [[unlikely]] {
        victim ^= 1U;
    }
    set.NextEvict = victim ^ 1U;
    CachedPolar3x3Entry& slot = set.Ways[victim];
    PopulatePolar3x3Entry(slot, rows, bits);
    return slot;
}

bool InterpolateRigidTransform3x4(
    const std::array<float, 4>* before,
    const std::array<float, 4>* after,
    float alpha, std::array<float, 4>* output,
    float* absQuatDotOut = nullptr) noexcept {
    // Pure-translation fast path: when the 3x3 upper-left matrix is bit-identical
    // and orthogonal/non-degenerate, SLERP(q, q, alpha) == q and scale is unchanged,
    // so output is exact 3x3 copy + linear translation without sqrt/quat/recompose.
    if (Matrix3x3RowsEqual(before, after)) {
        const float n0 = before[0][0] * before[0][0] + before[1][0] * before[1][0] + before[2][0] * before[2][0];
        const float n1 = before[0][1] * before[0][1] + before[1][1] * before[1][1] + before[2][1] * before[2][1];
        const float n2 = before[0][2] * before[0][2] + before[1][2] * before[1][2] + before[2][2] * before[2][2];
        const float tSqA = before[0][3] * before[0][3] + before[1][3] * before[1][3] + before[2][3] * before[2][3];
        const float tSqB = after[0][3] * after[0][3] + after[1][3] * after[1][3] + after[2][3] * after[2][3];
        if (n0 > 1.0e-12F && n1 > 1.0e-12F && n2 > 1.0e-12F &&
            (n0 + n1 + n2 + tSqA + tSqB) < 1.0e36F) [[likely]] {
            const float d01 = before[0][0] * before[0][1] + before[1][0] * before[1][1] + before[2][0] * before[2][1];
            const float d02 = before[0][0] * before[0][2] + before[1][0] * before[1][2] + before[2][0] * before[2][2];
            const float d12 = before[0][1] * before[0][2] + before[1][1] * before[1][2] + before[2][1] * before[2][2];
            if (d01 * d01 <= 1.0e-4F * n0 * n1 &&
                d02 * d02 <= 1.0e-4F * n0 * n2 &&
                d12 * d12 <= 1.0e-4F * n1 * n2) [[likely]] {
                for (int r = 0; r < 3; ++r) {
                    output[r][0] = before[r][0];
                    output[r][1] = before[r][1];
                    output[r][2] = before[r][2];
                    output[r][3] = before[r][3] + (after[r][3] - before[r][3]) * alpha;
                }
                if (absQuatDotOut != nullptr) {
                    *absQuatDotOut = 1.0F;
                }
                return true;
            }
        }
    }
    DecomposedRigid3x4 colA, colB;
    float colCosA = 1.0F, colCosB = 1.0F;
    const bool colOkA = TryDecomposeRigid3x4<true>(before, colA, colCosA);
    if (!colOkA) [[unlikely]] {
        return InterpolateRigidTransform3x4Fallback(before, after, alpha, false, output, absQuatDotOut);
    }
    if (colCosA == 0.0F) [[likely]] {
        float qa[4], qb[4];
        float scaleB[3];
        float transB[3];
        bool reflB;
        if (Matrix3x3RowsEqual(before, after)) {
            const float n0 = after[0][0] * after[0][0] + after[1][0] * after[1][0] + after[2][0] * after[2][0];
            const float n1 = after[0][1] * after[0][1] + after[1][1] * after[1][1] + after[2][1] * after[2][1];
            const float n2 = after[0][2] * after[0][2] + after[1][2] * after[1][2] + after[2][2] * after[2][2];
            const float tSqB = after[0][3] * after[0][3] + after[1][3] * after[1][3] + after[2][3] * after[2][3];
            if (!((n0 + n1 + n2 + tSqB) < 1.0e36F)) [[unlikely]] return false;
            MatrixToQuaternion(colA.R, qa[0], qa[1], qa[2], qa[3]);
            qb[0] = qa[0]; qb[1] = qa[1]; qb[2] = qa[2]; qb[3] = qa[3];
            scaleB[0] = colA.Scale[0]; scaleB[1] = colA.Scale[1]; scaleB[2] = colA.Scale[2];
            transB[0] = after[0][3]; transB[1] = after[1][3]; transB[2] = after[2][3];
            reflB = colA.Reflected;
        } else {
            const bool colOkB = TryDecomposeRigid3x4<true>(after, colB, colCosB);
            if (!colOkB || colCosB != 0.0F) [[unlikely]] {
                return InterpolateRigidTransform3x4Fallback(before, after, alpha, colOkB, output, absQuatDotOut);
            }
            MatrixToQuaternion(colA.R, qa[0], qa[1], qa[2], qa[3]);
            MatrixToQuaternion(colB.R, qb[0], qb[1], qb[2], qb[3]);
            scaleB[0] = colB.Scale[0]; scaleB[1] = colB.Scale[1]; scaleB[2] = colB.Scale[2];
            transB[0] = colB.Translation[0]; transB[1] = colB.Translation[1]; transB[2] = colB.Translation[2];
            reflB = colB.Reflected;
        }
        return BlendQuatScaleRigid3x4<true>(
            qa, colA.Scale, colA.Translation, colA.Reflected,
            qb, scaleB, transB, reflB,
            alpha, output, absQuatDotOut);
    }
    const bool colOkB = TryDecomposeRigid3x4<true>(after, colB, colCosB);
    return InterpolateRigidTransform3x4Fallback(before, after, alpha, colOkB, output, absQuatDotOut);
}

inline bool BlendCachedPolarTransform3x4(
    const float qa[4], const float sa[3][3], const float transA[3], bool reflA,
    const float qb[4], const float sb[3][3], const float transB[3], bool reflB,
    float alpha, std::array<std::array<float, 4>, 3>& outRows,
    float* absQuatDotOut = nullptr) noexcept {
    if (reflA != reflB) return false;
    const float t = alpha;
    const float oneMinusT = 1.0F - t;
    float st[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            st[i][j] = oneMinusT * sa[i][j] + t * sb[i][j];
        }
    }
    if (t > 1.0F) {
        const float detSt =
            st[0][0] * (st[1][1] * st[2][2] - st[1][2] * st[2][1]) -
            st[0][1] * (st[1][0] * st[2][2] - st[1][2] * st[2][0]) +
            st[0][2] * (st[1][0] * st[2][1] - st[1][1] * st[2][0]);
        if ((reflA ? -detSt : detSt) <= 1.0e-6F) return false;
    }
    float r00, r01, r02, r10, r11, r12, r20, r21, r22;
    if (!SlerpUnitQuaternionsToMatrix(qa, qb, t, oneMinusT,
                                      r00, r01, r02, r10, r11, r12, r20, r21, r22,
                                      absQuatDotOut)) {
        return false;
    }
    const float rt[3][3] = {
        {r00, r01, r02},
        {r10, r11, r12},
        {r20, r21, r22},
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            outRows[i][j] = rt[i][0] * st[0][j] + rt[i][1] * st[1][j] + rt[i][2] * st[2][j];
        }
        outRows[i][3] = oneMinusT * transA[i] + t * transB[i];
    }
    return true;
}

[[gnu::noinline]] bool InterpolatePolarTransform3x4(
    const std::array<float, 4>* before,
    const std::array<float, 4>* after,
    float alpha, std::array<std::array<float, 4>, 3>& outRows,
    float* absQuatDotOut = nullptr) noexcept {
    const CachedPolar3x3Entry& ea = LookupPolar3x3Cached(before);
    if (ea.Status != 1U || !TranslationWithinFrobBoundDouble(ea, before)) return false;
    const bool same3x3 = Matrix3x3RowsEqual(before, after);
    const CachedPolar3x3Entry& eb = same3x3 ? ea : LookupPolar3x3Cached(after, &ea);
    if (eb.Status != 1U || !TranslationWithinFrobBoundDouble(eb, after)) return false;

    const float transA[3] = {before[0][3], before[1][3], before[2][3]};
    const float transB[3] = {after[0][3], after[1][3], after[2][3]};
    return BlendCachedPolarTransform3x4(
        ea.Q, ea.S, transA, ea.Reflected != 0U,
        eb.Q, eb.S, transB, eb.Reflected != 0U,
        alpha, outRows, absQuatDotOut);
}

// Fast exact validity check for unchanged skeletal slots without running polar
// decomposition or polluting Polar3x3CacheTable: any 3x3 matrix with
// frobSq in (1e-6, 1e14), totalSq < 1e36, and |det| > 1e-3 * rms^3 has
// condition number < 2600 and gamma in (1e-7, 3e6) subset (1e-9, 1e9), so
// Higham Frobenius-scaled Newton is guaranteed to converge in <= 6 steps.
// Only the thin near-singular/extreme sliver falls back to Polar3x3CacheTable.
inline bool IsValidTransform3x4(const std::array<float, 4>* rows) noexcept {
    if (IsRigidTransform3x3(rows)) return true;
    const auto& r0 = rows[0];
    const auto& r1 = rows[1];
    const auto& r2 = rows[2];
    const double m00 = r0[0], m01 = r0[1], m02 = r0[2];
    const double m10 = r1[0], m11 = r1[1], m12 = r1[2];
    const double m20 = r2[0], m21 = r2[1], m22 = r2[2];
    const double frobSq =
        m00 * m00 + m01 * m01 + m02 * m02 +
        m10 * m10 + m11 * m11 + m12 * m12 +
        m20 * m20 + m21 * m21 + m22 * m22;
    const double t0 = r0[3], t1 = r1[3], t2 = r2[3];
    const double totalSq = frobSq + t0 * t0 + t1 * t1 + t2 * t2;
    if (!(totalSq < 1.0e36) || !(frobSq > 1.0e-8)) return false;
    const double det =
        m00 * (m11 * m22 - m12 * m21) -
        m01 * (m10 * m22 - m12 * m20) +
        m02 * (m10 * m21 - m11 * m20);
    const double rms = std::sqrt(frobSq / 3.0);
    const double rms3 = rms * rms * rms;
    const double absDet = std::fabs(det);
    if (!(absDet > 1.0e-4 * rms3)) return false;
    if (frobSq > 1.0e-6 && frobSq < 1.0e14 && absDet > 1.0e-3 * rms3) [[likely]] {
        return true;
    }
    const CachedPolar3x3Entry& e = LookupPolar3x3Cached(rows);
    return e.Status == 1U && TranslationWithinFrobBoundDouble(e, rows);
}

bool TryInvertAffine3x4(const std::array<float, 4>* rows,
                        double out[3][4]) noexcept {
    const double a = rows[0][0], b = rows[0][1], c = rows[0][2];
    const double d = rows[1][0], e = rows[1][1], f = rows[1][2];
    const double g = rows[2][0], h = rows[2][1], k = rows[2][2];
    const double frobSq =
        a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h + k * k;
    if (!(frobSq > 1.0e-12) || !(frobSq < 1.0e36)) return false;
    const double c00 = e * k - f * h;
    const double c01 = c * h - b * k;
    const double c02 = b * f - c * e;
    const double c10 = f * g - d * k;
    const double c11 = a * k - c * g;
    const double c12 = c * d - a * f;
    const double c20 = d * h - e * g;
    const double c21 = b * g - a * h;
    const double c22 = a * e - b * d;
    const double det = a * c00 + b * c10 + c * c20;
    const double rms = std::sqrt(frobSq / 3.0);
    if (!(std::fabs(det) > 1.0e-6 * rms * rms * rms)) return false;
    const double invDet = 1.0 / det;
    out[0][0] = c00 * invDet; out[0][1] = c01 * invDet; out[0][2] = c02 * invDet;
    out[1][0] = c10 * invDet; out[1][1] = c11 * invDet; out[1][2] = c12 * invDet;
    out[2][0] = c20 * invDet; out[2][1] = c21 * invDet; out[2][2] = c22 * invDet;
    const double tx = rows[0][3], ty = rows[1][3], tz = rows[2][3];
    for (int r = 0; r < 3; ++r) {
        out[r][3] = -(out[r][0] * tx + out[r][1] * ty + out[r][2] * tz);
    }
    return true;
}

inline void MultiplyAffine3x4(const double a[3][4],
                              const std::array<float, 4>* b,
                              std::array<std::array<float, 4>, 3>& out) noexcept {
#if defined(__SSE2__)
    const __m128 bf0 = _mm_loadu_ps(b[0].data());
    const __m128 bf1 = _mm_loadu_ps(b[1].data());
    const __m128 bf2 = _mm_loadu_ps(b[2].data());
    const __m128d b0lo = _mm_cvtps_pd(bf0);
    const __m128d b0hi = _mm_cvtps_pd(_mm_movehl_ps(bf0, bf0));
    const __m128d b1lo = _mm_cvtps_pd(bf1);
    const __m128d b1hi = _mm_cvtps_pd(_mm_movehl_ps(bf1, bf1));
    const __m128d b2lo = _mm_cvtps_pd(bf2);
    const __m128d b2hi = _mm_cvtps_pd(_mm_movehl_ps(bf2, bf2));
    for (int r = 0; r < 3; ++r) {
        const __m128d a0 = _mm_set1_pd(a[r][0]);
        const __m128d a1 = _mm_set1_pd(a[r][1]);
        const __m128d a2 = _mm_set1_pd(a[r][2]);
        const __m128d a3 = _mm_set_pd(a[r][3], 0.0);
        const __m128d lo = _mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, b0lo), _mm_mul_pd(a1, b1lo)),
                                      _mm_mul_pd(a2, b2lo));
        const __m128d hi = _mm_add_pd(
            _mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, b0hi), _mm_mul_pd(a1, b1hi)),
                       _mm_mul_pd(a2, b2hi)),
            a3);
        const __m128 flo = _mm_cvtpd_ps(lo);
        const __m128 fhi = _mm_cvtpd_ps(hi);
        _mm_storeu_ps(out[r].data(), _mm_movelh_ps(flo, fhi));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t bf0 = vld1q_f32(b[0].data());
    const float32x4_t bf1 = vld1q_f32(b[1].data());
    const float32x4_t bf2 = vld1q_f32(b[2].data());
    const float64x2_t b0lo = vcvt_f64_f32(vget_low_f32(bf0));
    const float64x2_t b0hi = vcvt_high_f64_f32(bf0);
    const float64x2_t b1lo = vcvt_f64_f32(vget_low_f32(bf1));
    const float64x2_t b1hi = vcvt_high_f64_f32(bf1);
    const float64x2_t b2lo = vcvt_f64_f32(vget_low_f32(bf2));
    const float64x2_t b2hi = vcvt_high_f64_f32(bf2);
    for (int r = 0; r < 3; ++r) {
        const float64x2_t a0 = vdupq_n_f64(a[r][0]);
        const float64x2_t a1 = vdupq_n_f64(a[r][1]);
        const float64x2_t a2 = vdupq_n_f64(a[r][2]);
        const float64x2_t a3 = vsetq_lane_f64(a[r][3], vdupq_n_f64(0.0), 1);
        const float64x2_t lo = vaddq_f64(vaddq_f64(vmulq_f64(a0, b0lo), vmulq_f64(a1, b1lo)),
                                         vmulq_f64(a2, b2lo));
        const float64x2_t hi = vaddq_f64(
            vaddq_f64(vaddq_f64(vmulq_f64(a0, b0hi), vmulq_f64(a1, b1hi)),
                      vmulq_f64(a2, b2hi)),
            a3);
        vst1q_f32(out[r].data(), vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)));
    }
#else
    for (int r = 0; r < 3; ++r) {
        const double a0 = a[r][0], a1 = a[r][1], a2 = a[r][2], a3 = a[r][3];
        out[r][0] = static_cast<float>(a0 * b[0][0] + a1 * b[1][0] + a2 * b[2][0]);
        out[r][1] = static_cast<float>(a0 * b[0][1] + a1 * b[1][1] + a2 * b[2][1]);
        out[r][2] = static_cast<float>(a0 * b[0][2] + a1 * b[1][2] + a2 * b[2][2]);
        out[r][3] = static_cast<float>(a0 * b[0][3] + a1 * b[1][3] + a2 * b[2][3] + a3);
    }
#endif
}

inline void ComposeAffine3x4(const std::array<std::array<float, 4>, 3>& a,
                             const std::array<std::array<float, 4>, 3>& b,
                             std::array<std::array<float, 4>, 3>& out) noexcept {
#if defined(__SSE2__)
    const __m128 bf0 = _mm_loadu_ps(b[0].data());
    const __m128 bf1 = _mm_loadu_ps(b[1].data());
    const __m128 bf2 = _mm_loadu_ps(b[2].data());
    const __m128d b0lo = _mm_cvtps_pd(bf0);
    const __m128d b0hi = _mm_cvtps_pd(_mm_movehl_ps(bf0, bf0));
    const __m128d b1lo = _mm_cvtps_pd(bf1);
    const __m128d b1hi = _mm_cvtps_pd(_mm_movehl_ps(bf1, bf1));
    const __m128d b2lo = _mm_cvtps_pd(bf2);
    const __m128d b2hi = _mm_cvtps_pd(_mm_movehl_ps(bf2, bf2));
    for (int r = 0; r < 3; ++r) {
        const __m128d a0 = _mm_set1_pd(static_cast<double>(a[r][0]));
        const __m128d a1 = _mm_set1_pd(static_cast<double>(a[r][1]));
        const __m128d a2 = _mm_set1_pd(static_cast<double>(a[r][2]));
        const __m128d a3 = _mm_set_pd(static_cast<double>(a[r][3]), 0.0);
        const __m128d lo = _mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, b0lo), _mm_mul_pd(a1, b1lo)),
                                      _mm_mul_pd(a2, b2lo));
        const __m128d hi = _mm_add_pd(
            _mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, b0hi), _mm_mul_pd(a1, b1hi)),
                       _mm_mul_pd(a2, b2hi)),
            a3);
        const __m128 flo = _mm_cvtpd_ps(lo);
        const __m128 fhi = _mm_cvtpd_ps(hi);
        _mm_storeu_ps(out[r].data(), _mm_movelh_ps(flo, fhi));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t bf0 = vld1q_f32(b[0].data());
    const float32x4_t bf1 = vld1q_f32(b[1].data());
    const float32x4_t bf2 = vld1q_f32(b[2].data());
    const float64x2_t b0lo = vcvt_f64_f32(vget_low_f32(bf0));
    const float64x2_t b0hi = vcvt_high_f64_f32(bf0);
    const float64x2_t b1lo = vcvt_f64_f32(vget_low_f32(bf1));
    const float64x2_t b1hi = vcvt_high_f64_f32(bf1);
    const float64x2_t b2lo = vcvt_f64_f32(vget_low_f32(bf2));
    const float64x2_t b2hi = vcvt_high_f64_f32(bf2);
    for (int r = 0; r < 3; ++r) {
        const float64x2_t a0 = vdupq_n_f64(static_cast<double>(a[r][0]));
        const float64x2_t a1 = vdupq_n_f64(static_cast<double>(a[r][1]));
        const float64x2_t a2 = vdupq_n_f64(static_cast<double>(a[r][2]));
        const float64x2_t a3 = vsetq_lane_f64(static_cast<double>(a[r][3]), vdupq_n_f64(0.0), 1);
        const float64x2_t lo = vaddq_f64(vaddq_f64(vmulq_f64(a0, b0lo), vmulq_f64(a1, b1lo)),
                                         vmulq_f64(a2, b2lo));
        const float64x2_t hi = vaddq_f64(
            vaddq_f64(vaddq_f64(vmulq_f64(a0, b0hi), vmulq_f64(a1, b1hi)),
                      vmulq_f64(a2, b2hi)),
            a3);
        vst1q_f32(out[r].data(), vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)));
    }
#else
    for (int r = 0; r < 3; ++r) {
        const double a0 = a[r][0], a1 = a[r][1], a2 = a[r][2], a3 = a[r][3];
        out[r][0] = static_cast<float>(a0 * b[0][0] + a1 * b[1][0] + a2 * b[2][0]);
        out[r][1] = static_cast<float>(a0 * b[0][1] + a1 * b[1][1] + a2 * b[2][1]);
        out[r][2] = static_cast<float>(a0 * b[0][2] + a1 * b[1][2] + a2 * b[2][2]);
        out[r][3] = static_cast<float>(a0 * b[0][3] + a1 * b[1][3] + a2 * b[2][3] + a3);
    }
#endif
}

bool IsRigidRootScaleEligible(bool reflA, const float scaleA[3],
                              bool reflB, const float scaleB[3]) noexcept {
    if (reflA != reflB) return false;
    const float a0 = std::fabs(scaleA[0]);
    const float a1 = std::fabs(scaleA[1]);
    const float a2 = std::fabs(scaleA[2]);
    const float b0 = std::fabs(scaleB[0]);
    const float b1 = std::fabs(scaleB[1]);
    const float b2 = std::fabs(scaleB[2]);
    const float aMin = std::min(a0, std::min(a1, a2));
    const float aMax = std::max(a0, std::max(a1, a2));
    const float bMin = std::min(b0, std::min(b1, b2));
    const float bMax = std::max(b0, std::max(b1, b2));
    if (!(aMin > 0.0F) || !(bMin > 0.0F)) return false;
    // Isotropic at both steps, |det| near 1, and stable scale across the step
    // so inv(M_0) cannot distort relative bones or inflate them by (a+b)^2/(4ab).
    if (aMax > 1.05F * aMin || bMax > 1.05F * bMin) return false;
    const float detA = a0 * a1 * a2;
    const float detB = b0 * b1 * b2;
    if (detA < 0.5F || detA > 2.0F || detB < 0.5F || detB > 2.0F) return false;
    const float minAll = std::min(aMin, bMin);
    const float maxAll = std::max(aMax, bMax);
    return maxAll <= 1.05F * minAll;
}

std::optional<PlaceView> InvertPlaceViewCached(const std::array<float, 4>* viewRows) noexcept {
    struct CachedView {
        std::array<std::array<float, 4>, 3> Rows{};
        std::optional<PlaceView> View;
        bool Used = false;
    };
    thread_local std::array<CachedView, 4> cache{};
    thread_local size_t nextSlot = 0U;
    for (const auto& entry : cache) {
        if (entry.Used && Sm3dlPicaBytesEqualFixed16<48>(entry.Rows.data(), viewRows)) {
            return entry.View;
        }
    }
    auto& slot = cache[nextSlot];
    nextSlot = (nextSlot + 1U) & 3U;
    std::memcpy(slot.Rows.data(), viewRows, 48U);
    slot.View = InvertPlaceView({viewRows[0], viewRows[1], viewRows[2]});
    slot.Used = true;
    return slot.View;
}

bool RootPlaceJumps(const std::array<std::array<float, 4>, 96>& before,
                    const std::array<std::array<float, 4>, 96>& after,
                    size_t rootStart, bool& usedCameraView) noexcept {
    const std::array<float, 4>* b = &before[rootStart];
    const std::array<float, 4>* a = &after[rootStart];
    if (!Rows3AllPlain(b) || !Rows3AllPlain(a)) {
        return true;
    }
    // World-space PlaceView is the identity (zero translation): compute
    // MatrixPlace + PlaceCost directly without a 3x3 identity multiply.
    float normB = 0.0F;
    float normA = 0.0F;
    float linearDiffSq = 0.0F;
    for (size_t r = 0; r < 3U; ++r) {
        for (size_t c = 0; c < 3U; ++c) {
            const float vb = b[r][c];
            const float va = a[r][c];
            normB += vb * vb;
            normA += va * va;
            const float d = vb - va;
            linearDiffSq += d * d;
        }
    }
    const float lenB = SqrtPositiveFast(normB);
    const float lenA = SqrtPositiveFast(normA);
    if (!PlainFloat(lenB) || !PlainFloat(lenA)) {
        return true;
    }
    const float dx = a[0][3] - b[0][3];
    const float dy = a[1][3] - b[1][3];
    const float dz = a[2][3] - b[2][3];
    float bestTransSq = dx * dx + dy * dy + dz * dz;
    const float scale = 0.5F * (lenB + lenA) + 1.0e-6F;
    float bestCost = SqrtPositiveFast(bestTransSq) +
                     kPlaceLinearWeight * SqrtPositiveFast(linearDiffSq) / scale;
    constexpr float kMaxRootTranslation = 120.0F;
    // Since sqrt(viewTransSq) <= viewCost, if bestCost <= kMaxRootTranslation
    // (<= kPlaceMaxThreshold), any viewCost < bestCost also satisfies
    // viewTransSq < kMaxRootTranslation^2, so the answer is guaranteed false.
    if (bestCost <= kMaxRootTranslation) [[likely]] {
        return false;
    }
    usedCameraView = true;
    const auto prevView = InvertPlaceViewCached(&before[0x5AU]);
    const auto curView = InvertPlaceViewCached(&after[0x5AU]);
    if (prevView && curView) {
        DrawPlace vFrom, vTo;
        if (MatrixPlace(b, *prevView, vFrom) && MatrixPlace(a, *curView, vTo)) {
            const float viewCost = PlaceCost(vFrom, vTo);
            if (viewCost < bestCost) {
                bestCost = viewCost;
                const float vdx = vTo.Translation[0] - vFrom.Translation[0];
                const float vdy = vTo.Translation[1] - vFrom.Translation[1];
                const float vdz = vTo.Translation[2] - vFrom.Translation[2];
                bestTransSq = vdx * vdx + vdy * vdy + vdz * vdz;
            }
        }
    }
    return bestCost > kPlaceMaxThreshold ||
           bestTransSq > kMaxRootTranslation * kMaxRootTranslation;
}

// Two-stage admission-filtered per-thread memo of completed multi-bone palette
// blends (B37). Skinned characters split into many submesh draws share the
// same bone palette (e.g. Mario's ~30 draws per frame in World 3-2).
// - Unique draws (seen once) hash only the 3-row root bone (96 bytes), scan
//   32 uint64 tags in L1 (4 cache lines), record an 8-byte seen tag, and skip
//   the ~3 KB memo copy completely.
// - On the 2nd draw with the same root bone, the blended palette is admitted
//   into one of 16 clock-LRU slots; draws #3..#N replay bit-identical outputs
//   after verifying every inspected input row (plus camera view if used).
struct PaletteMemoEntry {
    static constexpr size_t kMaxRows = 86U;
    static constexpr size_t kMaxSlots = 29U;
    uint32_t AlphaBits = 0U;
    uint8_t Base = 0U;
    uint8_t TrimmedEnd = 0U;
    uint8_t InspectedRows = 0U;
    uint8_t PendingCount = 0U;
    uint8_t PaletteSlotCount = 0U;
    uint8_t Flags = 0U;  // bit0=Used, bit1=SawAnyValidBone, bit2=PaletteFailed, bit3=StoppedEarly, bit4=UsedCam
    uint32_t ReferencedSlotMask = 0U;
    std::array<uint8_t, kMaxSlots> PaletteSlots{};
    std::array<uint8_t, kMaxSlots> PendingStarts{};
    std::array<std::array<float, 4>, 3> CamBefore{};
    std::array<std::array<float, 4>, 3> CamAfter{};
    std::array<std::array<float, 4>, kMaxRows> BeforeRows{};
    std::array<std::array<float, 4>, kMaxRows> AfterRows{};
    std::array<std::array<std::array<float, 4>, 3>, kMaxSlots> PendingRows{};
};

struct PaletteMemoTable {
    static constexpr size_t kEntries = 16U;
    static constexpr size_t kSeenSize = 16U;
    alignas(64) std::array<uint64_t, kEntries> EntryTags{};
    alignas(64) std::array<uint64_t, kSeenSize> SeenTags{};
    std::array<uint8_t, kEntries> ClockRef{};
    uint8_t NextInsert = 0U;
    uint8_t SeenNext = 0U;
    std::array<PaletteMemoEntry, kEntries> Entries{};
};

inline bool RowsRangeEqual(
    const std::array<float, 4>* a,
    const std::array<float, 4>* b,
    size_t rowCount) noexcept {
#if defined(__SSE2__)
    size_t i = 0U;
    __m128i acc = _mm_setzero_si128();
    for (; i + 4U <= rowCount; i += 4U) {
        const __m128i d0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[i].data())),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].data())));
        const __m128i d1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[i + 1U].data())),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i + 1U].data())));
        const __m128i d2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[i + 2U].data())),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i + 2U].data())));
        const __m128i d3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[i + 3U].data())),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i + 3U].data())));
        acc = _mm_or_si128(acc, _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3)));
    }
    for (; i < rowCount; ++i) {
        const __m128i d = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[i].data())),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[i].data())));
        acc = _mm_or_si128(acc, d);
    }
    return _mm_movemask_epi8(_mm_cmpeq_epi8(acc, _mm_setzero_si128())) == 0xFFFF;
#elif defined(__aarch64__) && defined(__ARM_NEON)
    size_t i = 0U;
    uint32x4_t acc = vdupq_n_u32(0U);
    for (; i + 4U <= rowCount; i += 4U) {
        const uint32x4_t d0 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[i].data())),
                                        vld1q_u32(reinterpret_cast<const uint32_t*>(b[i].data())));
        const uint32x4_t d1 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[i + 1U].data())),
                                        vld1q_u32(reinterpret_cast<const uint32_t*>(b[i + 1U].data())));
        const uint32x4_t d2 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[i + 2U].data())),
                                        vld1q_u32(reinterpret_cast<const uint32_t*>(b[i + 2U].data())));
        const uint32x4_t d3 = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[i + 3U].data())),
                                        vld1q_u32(reinterpret_cast<const uint32_t*>(b[i + 3U].data())));
        acc = vorrq_u32(acc, vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3)));
    }
    for (; i < rowCount; ++i) {
        const uint32x4_t d = veorq_u32(vld1q_u32(reinterpret_cast<const uint32_t*>(a[i].data())),
                                       vld1q_u32(reinterpret_cast<const uint32_t*>(b[i].data())));
        acc = vorrq_u32(acc, d);
    }
    return vmaxvq_u32(acc) == 0U;
#else
    return std::memcmp(a, b, rowCount * 16U) == 0;
#endif
}

[[gnu::always_inline]] inline uint64_t HashPaletteRootTag(
    size_t base, uint32_t alphaBits, uint32_t referencedSlotMask,
    const std::array<float, 4>* beforeBase,
    const std::array<float, 4>* afterBase) noexcept {
    uint64_t h0 = (static_cast<uint64_t>(base) |
                   (static_cast<uint64_t>(alphaBits) << 8U)) *
                  0x9e3779b97f4a7c15ULL;
    h0 ^= static_cast<uint64_t>(referencedSlotMask) * 0xbf58476d1ce4e5b9ULL;
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    const auto* pb = reinterpret_cast<const uint8_t*>(beforeBase);
    const auto* pa = reinterpret_cast<const uint8_t*>(afterBase);
    for (size_t off = 0U; off < 48U; off += 16U) {
        uint64_t b0, b1, a0, a1;
        std::memcpy(&b0, pb + off, 8U);
        std::memcpy(&b1, pb + off + 8U, 8U);
        std::memcpy(&a0, pa + off, 8U);
        std::memcpy(&a1, pa + off + 8U, 8U);
        h0 = (h0 ^ (b0 + a0 * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        h1 = (h1 ^ (b1 + a1 * 0x94d049bb133111ebULL)) * 0x94d049bb133111ebULL;
    }
    const uint64_t h = (h0 ^ (h1 >> 17U)) * 0x94d049bb133111ebULL;
    const uint64_t tag = h ^ (h >> 32U);
    return tag != 0U ? tag : 1ULL;
}

bool DecodeParticleVertexAttribute(Sm3dlPicaVertexFormat format, std::span<const uint8_t> bytes,
                                   size_t byteOffset, uint8_t componentCount, std::array<float, 4>& out) {
    const size_t elemSize = VertexFormatByteSize(format);
    const size_t count = std::min<size_t>(componentCount, 4U);
    if (elemSize == 0U || byteOffset > bytes.size() || count * elemSize > bytes.size() - byteOffset) {
        return false;
    }
    out = {0.0F, 0.0F, 0.0F, 1.0F};
    const uint8_t* ptr = bytes.data() + byteOffset;
    for (size_t i = 0; i < count; ++i) {
        switch (format) {
        case Sm3dlPicaVertexFormat::SignedByte: {
            int8_t v = 0;
            std::memcpy(&v, ptr + i, 1U);
            out[i] = static_cast<float>(v);
            break;
        }
        case Sm3dlPicaVertexFormat::UnsignedByte: {
            out[i] = static_cast<float>(ptr[i]);
            break;
        }
        case Sm3dlPicaVertexFormat::SignedShort: {
            int16_t v = 0;
            std::memcpy(&v, ptr + i * 2U, 2U);
            out[i] = static_cast<float>(v);
            break;
        }
        case Sm3dlPicaVertexFormat::Float: {
            float v = 0.0F;
            std::memcpy(&v, ptr + i * 4U, 4U);
            out[i] = v;
            break;
        }
        }
    }
    return true;
}

// Per-thread 4-way set-associative cache of single-vertex exact uniform read
// masks resolved by EvaluatePicaVertexProgramOnCpu. Each entry records the
// exact discrete float uniform rows (MOVA/CMP->branch taint) and discrete
// attribute values observed during evaluation, guaranteeing bit-exact reuse
// across hundreds of rigid draws sharing the same skinned shader per step.
struct ConstantIndexedReadsCacheEntry {
    static constexpr size_t kMaxAttrs = 8U;
    static constexpr size_t kMaxDiscreteRows = 16U;
    std::shared_ptr<const std::vector<uint32_t>> ProgramWords;
    std::shared_ptr<const std::vector<uint32_t>> SwizzleWords;
    uint32_t MainOffset = 0U;
    uint32_t BooleanMask = 0U;
    uint16_t DiscreteAttrMask = 0U;
    uint8_t AttrCount = 0U;
    uint8_t DiscreteRowCount = 0U;
    uint8_t Valid = 0U;
    uint8_t Completed = 0U;
    uint8_t IndexedOnly = 0U;
    std::array<std::array<uint8_t, 4>, 4> Integers{};
    std::array<uint8_t, kMaxAttrs> AttrIdx{};
    std::array<std::array<float, 4>, kMaxAttrs> AttrVal{};
    std::array<uint8_t, kMaxDiscreteRows> DiscreteRowIdx{};
    std::array<std::array<float, 4>, kMaxDiscreteRows> DiscreteRowVal{};
    RowMask ExactReads{};
};

struct ConstantIndexedReadsCacheSet {
    static constexpr size_t kWays = 4U;
    std::array<ConstantIndexedReadsCacheEntry, kWays> Ways{};
    uint8_t NextEvict = 0U;
};

struct ConstantIndexedReadsCacheTable {
    static constexpr size_t kSets = 32U;
    std::array<ConstantIndexedReadsCacheSet, kSets> Sets{};
};

// 512-entry (256x2-way LRU) memo for repeated 3x3 rigid rotation/scale
// matrix blends across draws within a step (e.g. static world chunks sharing the
// moving camera view orientation with distinct world-space translations). Keying
// strictly on (alpha, before_3x3, after_3x3) lets dozens of axis-aligned chunks
// reuse the exact quaternion/SLERP/scale blend while still blending each draw's
// own translation column inline and preserving the exact < 1e36 Frobenius guard.
struct DirectRigidMemoEntry {
    uint32_t AlphaBits = 0U;
    uint8_t Status = 0U;   // 0=Empty, 1=Success, 2=Fail
    uint8_t Same3x3 = 0U;  // 1 when before_3x3 == after_3x3
    uint8_t Pad[2]{};
    float FrobA = 0.0F;
    float FrobB = 0.0F;
    uint32_t Before3x3[9]{};
    uint32_t After3x3[9]{};
    float Out3x3[3][3]{};
};

struct DirectRigidMemoSet {
    DirectRigidMemoEntry Ways[2]{};
    uint8_t NextEvict = 0U;
};

struct DirectRigidMemoTable {
    static constexpr size_t kSets = 256U;
    std::array<DirectRigidMemoSet, kSets> Sets{};
};

inline bool InterpolateRigidTransform3x4Cached(
    const std::array<float, 4>* before,
    const std::array<float, 4>* after,
    float alpha, uint32_t alphaBits,
    std::array<float, 4>* output) noexcept {
    thread_local std::unique_ptr<DirectRigidMemoTable> table;
    if (!table) [[unlikely]] table = std::make_unique<DirectRigidMemoTable>();
    uint32_t beforeBits[9];
    uint32_t afterBits[9];
    LoadMatrix3x3Bits(before, beforeBits);
    LoadMatrix3x3Bits(after, afterBits);
    const bool same3x3 = Matrix3x3BitsEqual(beforeBits, afterBits);
    const uint64_t hA = HashMatrix3x3Bits(beforeBits);
    const uint64_t hB = same3x3 ? hA : HashMatrix3x3Bits(afterBits);
    const uint64_t tag =
        ((hA ^ (hB * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(alphaBits) * 0xBF58476D1CE4E5B9ULL)) *
         0x94D049BB133111EBULL);
    DirectRigidMemoSet& set =
        table->Sets[static_cast<size_t>((tag ^ (tag >> 32U)) & (DirectRigidMemoTable::kSets - 1U))];
    const float tSqA =
        before[0][3] * before[0][3] + before[1][3] * before[1][3] + before[2][3] * before[2][3];
    const float tSqB =
        after[0][3] * after[0][3] + after[1][3] * after[1][3] + after[2][3] * after[2][3];
    for (uint8_t way = 0U; way < 2U; ++way) {
        const DirectRigidMemoEntry& entry = set.Ways[way];
        if (entry.Status != 0U && entry.AlphaBits == alphaBits &&
            Matrix3x3BitsEqual(entry.Before3x3, beforeBits) &&
            Matrix3x3BitsEqual(entry.After3x3, afterBits)) {
            set.NextEvict = way ^ 1U;
            const bool transOk =
                entry.Same3x3 != 0U
                    ? ((entry.FrobA + tSqA + tSqB) < 1.0e36F)
                    : ((entry.FrobA + tSqA) < 1.0e36F && (entry.FrobB + tSqB) < 1.0e36F);
            if (!transOk) [[unlikely]] {
                return false;
            }
            if (entry.Status == 1U) [[likely]] {
                const float oneMinusT = 1.0F - alpha;
                for (int r = 0; r < 3; ++r) {
                    output[r][0] = entry.Out3x3[r][0];
                    output[r][1] = entry.Out3x3[r][1];
                    output[r][2] = entry.Out3x3[r][2];
                    output[r][3] =
                        entry.Same3x3 != 0U
                            ? (before[r][3] + (after[r][3] - before[r][3]) * alpha)
                            : (oneMinusT * before[r][3] + alpha * after[r][3]);
                }
                return true;
            }
            return false;
        }
    }
    const auto frob3x3 = [](const std::array<float, 4>* m) noexcept -> float {
        return m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2] +
               m[1][0] * m[1][0] + m[1][1] * m[1][1] + m[1][2] * m[1][2] +
               m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2];
    };
    const float frobA = frob3x3(before);
    const float frobB = same3x3 ? frobA : frob3x3(after);
    const bool ok = InterpolateRigidTransform3x4(before, after, alpha, output);
    const bool transValid =
        same3x3 ? ((frobA + tSqA + tSqB) < 1.0e36F)
                : ((frobA + tSqA) < 1.0e36F && (frobB + tSqB) < 1.0e36F);
    if (ok || transValid) {
        const uint8_t victim = (set.Ways[0].Status == 0U)
                                   ? 0U
                                   : ((set.Ways[1].Status == 0U) ? 1U : set.NextEvict);
        set.NextEvict = victim ^ 1U;
        DirectRigidMemoEntry& slot = set.Ways[victim];
        slot.AlphaBits = alphaBits;
        slot.Same3x3 = same3x3 ? 1U : 0U;
        slot.FrobA = frobA;
        slot.FrobB = frobB;
        std::memcpy(slot.Before3x3, beforeBits, sizeof(beforeBits));
        std::memcpy(slot.After3x3, afterBits, sizeof(afterBits));
        if (ok) {
            slot.Status = 1U;
            for (int r = 0; r < 3; ++r) {
                slot.Out3x3[r][0] = output[r][0];
                slot.Out3x3[r][1] = output[r][1];
                slot.Out3x3[r][2] = output[r][2];
            }
        } else {
            slot.Status = 2U;
        }
    }
    return ok;
}

// When every MOVA and dynamic branch controlling indexed uniform reads depends
// only on uniforms and PerInstance (fixed) vertex attributes -- never on any
// PerVertex attribute -- every vertex in the draw reads the exact same float
// uniform rows. Evaluating one vertex recovers that exact row mask so single-
// bone rigid draws using a shared skinned shader do not scan stale leftover
// palette registers from earlier draws in the frame.
bool ResolveConstantIndexedUniformReads(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    const DrawUniformReads& currentReads,
    RowMask& exactReadsOut) {
    if (currentReads.HasLoop) return false;
    const auto& curProg = current.VertexShader.TemporalProgram;
    const auto& prevProg = previous.VertexShader.TemporalProgram;
    if (!curProg || !prevProg ||
        !curProg->ProgramWords || curProg->ProgramWords->empty() ||
        !curProg->SwizzleWords || curProg->SwizzleWords->empty() ||
        !prevProg->ProgramWords || prevProg->ProgramWords->empty() ||
        !prevProg->SwizzleWords || prevProg->SwizzleWords->empty()) {
        return false;
    }
    if (current.VertexAttributes.empty() || previous.VertexAttributes.empty()) {
        return false;
    }
    const bool sameVariant =
        prevProg->ProgramWords.get() == curProg->ProgramWords.get() &&
        prevProg->SwizzleWords.get() == curProg->SwizzleWords.get() &&
        prevProg->MainOffset == curProg->MainOffset &&
        previous.VertexShader.Uniforms.BooleanMask == current.VertexShader.Uniforms.BooleanMask;
    const DrawUniformReads prevReads = sameVariant ? currentReads : UniformReadsByDraw(previous);
    if (prevReads.HasLoop) return false;

    // Fast discrete-only attribute collector: validates that no MOVA-tainted
    // attribute is PerVertex and decodes only attributes in `decodeMask` (the
    // discrete attributes inspected by the cache key). On a cold cache miss we
    // decode the remaining PerInstance attributes before running the CPU eval.
    const auto collectDiscreteAttrs =
        [](const Sm3dlPicaVulkanDrawPlan& draw, uint16_t movaAttrMask, uint16_t decodeMask,
           std::array<std::array<float, 4>, 16>& fixedAttrs) noexcept -> bool {
        const Sm3dlPicaVulkanVertexBinding* bindingById[16]{};
        for (const auto& binding : draw.VertexBindings) {
            if (binding.Binding < 16U) {
                bindingById[binding.Binding] = &binding;
            }
        }
        uint16_t perVertexMask = 0U;
        uint16_t decodedMask = 0U;
        for (const auto& attr : draw.VertexAttributes) {
            if (attr.Location >= 16U) continue;
            const Sm3dlPicaVulkanVertexBinding* matched =
                attr.Binding < 16U ? bindingById[attr.Binding] : nullptr;
            if (matched == nullptr) {
                for (const auto& binding : draw.VertexBindings) {
                    if (binding.Binding == attr.Binding) {
                        matched = &binding;
                        break;
                    }
                }
            }
            if (matched == nullptr) return false;
            const uint16_t locBit = static_cast<uint16_t>(1U << attr.Location);
            if (matched->InputRate == Sm3dlPicaVertexInputRate::PerVertex) {
                perVertexMask |= locBit;
                if ((movaAttrMask & locBit) != 0U) return false;
            } else if ((decodeMask & locBit) != 0U) {
                if (!DecodeParticleVertexAttribute(attr.Format, matched->ResolvedBytes(),
                                                   attr.ByteOffset, attr.ComponentCount,
                                                   fixedAttrs[attr.Location])) {
                    return false;
                }
                decodedMask |= locBit;
            }
        }
        if ((movaAttrMask & perVertexMask) != 0U) return false;
        uint16_t missing = static_cast<uint16_t>(decodeMask & ~decodedMask);
        while (missing != 0U) {
            const uint8_t idx = static_cast<uint8_t>(std::countr_zero(missing));
            fixedAttrs[idx] = {0.0F, 0.0F, 0.0F, 1.0F};
            missing &= static_cast<uint16_t>(missing - 1U);
        }
        return true;
    };

    const auto collectAllAttrs =
        [](const Sm3dlPicaVulkanDrawPlan& draw, uint16_t movaAttrMask,
           std::array<std::array<float, 4>, 16>& fixedAttrs) noexcept -> bool {
        const Sm3dlPicaVulkanVertexBinding* bindingById[16]{};
        for (const auto& binding : draw.VertexBindings) {
            if (binding.Binding < 16U) {
                bindingById[binding.Binding] = &binding;
            }
        }
        uint16_t perVertexMask = 0U;
        for (auto& vec : fixedAttrs) vec = {0.0F, 0.0F, 0.0F, 1.0F};
        for (const auto& attr : draw.VertexAttributes) {
            if (attr.Location >= 16U) continue;
            const Sm3dlPicaVulkanVertexBinding* matched =
                attr.Binding < 16U ? bindingById[attr.Binding] : nullptr;
            if (matched == nullptr) {
                for (const auto& binding : draw.VertexBindings) {
                    if (binding.Binding == attr.Binding) {
                        matched = &binding;
                        break;
                    }
                }
            }
            if (matched == nullptr) return false;
            if (matched->InputRate == Sm3dlPicaVertexInputRate::PerVertex) {
                perVertexMask |= static_cast<uint16_t>(1U << attr.Location);
            } else {
                if (!DecodeParticleVertexAttribute(attr.Format, matched->ResolvedBytes(),
                                                   attr.ByteOffset, attr.ComponentCount,
                                                   fixedAttrs[attr.Location])) {
                    return false;
                }
            }
        }
        return (movaAttrMask & perVertexMask) == 0U;
    };

    // Filter dynamic branch taint to ONLY the specific IFC/CALLC/JMPC PCs whose
    // bodies statically reach MOVA, an indexed float uniform read, or END. Later
    // unrelated lighting/fog branches comparing per-object matrices (c25..c27)
    // cannot alter IndexedRead and are excluded from the cache key.
    const bool useIndexedOnly =
        !currentReads.IndexedBranchOverflow && !prevReads.IndexedBranchOverflow;

    const auto evalOne = [&](const Sm3dlPicaVulkanDrawPlan& draw,
                             const DrawUniformReads& drawReads,
                             RowMask& readsOut,
                             const ConstantIndexedReadsCacheEntry*& hitEntryOut) -> bool {
        hitEntryOut = nullptr;
        const auto& prog = *draw.VertexShader.TemporalProgram;
        std::array<std::array<uint8_t, 4>, 4> ints{};
        for (size_t i = 0; i < 4U; ++i) {
            for (size_t c = 0; c < 4U; ++c) {
                ints[i][c] = static_cast<uint8_t>(draw.VertexShader.Uniforms.Integers[i][c] & 0xFFU);
            }
        }
        const uint16_t keyAttrMask =
            useIndexedOnly ? static_cast<uint16_t>(drawReads.MovaAttrMask | drawReads.IndexedAttrMask)
                           : drawReads.DiscreteAttrMask;
        const uint8_t indexedOnlyFlag = useIndexedOnly ? 1U : 0U;
        uint8_t attrIndices[ConstantIndexedReadsCacheEntry::kMaxAttrs];
        uint8_t attrCount = 0U;
        bool cacheable = true;
        {
            uint16_t mask = keyAttrMask;
            while (mask != 0U) {
                if (attrCount >= ConstantIndexedReadsCacheEntry::kMaxAttrs) {
                    cacheable = false;
                    break;
                }
                const uint8_t idx = static_cast<uint8_t>(std::countr_zero(mask));
                attrIndices[attrCount++] = idx;
                mask &= static_cast<uint16_t>(mask - 1U);
            }
        }

        std::array<std::array<float, 4>, 16> attrs;
        if (cacheable) {
            if (!collectDiscreteAttrs(draw, drawReads.MovaAttrMask, keyAttrMask, attrs)) {
                return false;
            }
        } else {
            if (!collectAllAttrs(draw, drawReads.MovaAttrMask, attrs)) {
                return false;
            }
        }

        ConstantIndexedReadsCacheSet* cacheSet = nullptr;
        const uint32_t boolMask = draw.VertexShader.Uniforms.BooleanMask;
        if (cacheable) {
            thread_local std::unique_ptr<ConstantIndexedReadsCacheTable> table;
            if (!table) [[unlikely]] table = std::make_unique<ConstantIndexedReadsCacheTable>();
            uint64_t h = (reinterpret_cast<uintptr_t>(prog.ProgramWords.get()) >> 4U) *
                         0x9e3779b97f4a7c15ULL;
            h ^= (reinterpret_cast<uintptr_t>(prog.SwizzleWords.get()) >> 4U) *
                 0xbf58476d1ce4e5b9ULL;
            h ^= (static_cast<uint64_t>(prog.MainOffset) |
                  (static_cast<uint64_t>(boolMask) << 16U) |
                  (static_cast<uint64_t>(keyAttrMask) << 32U) |
                  (static_cast<uint64_t>(indexedOnlyFlag) << 48U)) *
                 0x94d049bb133111ebULL;
            uint64_t i0 = 0U, i1 = 0U;
            std::memcpy(&i0, &ints, 8U);
            std::memcpy(&i1, reinterpret_cast<const uint8_t*>(&ints) + 8U, 8U);
            h = (h ^ i0) * 0x9e3779b97f4a7c15ULL;
            h = (h ^ i1) * 0xbf58476d1ce4e5b9ULL;
            for (uint8_t i = 0U; i < attrCount; ++i) {
                uint64_t a0 = 0U, a1 = 0U;
                std::memcpy(&a0, attrs[attrIndices[i]].data(), 8U);
                std::memcpy(&a1, attrs[attrIndices[i]].data() + 2U, 8U);
                h = (h ^ a0) * 0x9e3779b97f4a7c15ULL;
                h = (h ^ a1) * 0x94d049bb133111ebULL;
            }
            h ^= h >> 32U;
            cacheSet = &table->Sets[static_cast<size_t>(h & (ConstantIndexedReadsCacheTable::kSets - 1U))];
            for (size_t way = 0U; way < ConstantIndexedReadsCacheSet::kWays; ++way) {
                const auto& entry = cacheSet->Ways[way];
                if (entry.Valid == 0U ||
                    entry.IndexedOnly != indexedOnlyFlag ||
                    entry.ProgramWords.get() != prog.ProgramWords.get() ||
                    entry.SwizzleWords.get() != prog.SwizzleWords.get() ||
                    entry.MainOffset != prog.MainOffset ||
                    entry.BooleanMask != boolMask ||
                    entry.DiscreteAttrMask != keyAttrMask ||
                    std::memcmp(&entry.Integers, &ints, sizeof(ints)) != 0) {
                    continue;
                }
                bool match = true;
                for (uint8_t i = 0U; i < entry.AttrCount; ++i) {
                    if (!SameFloatRowBits(attrs[entry.AttrIdx[i]], entry.AttrVal[i])) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                const auto& floats = draw.VertexShader.Uniforms.Floats;
                for (uint8_t i = 0U; i < entry.DiscreteRowCount; ++i) {
                    if (!SameFloatRowBits(floats[entry.DiscreteRowIdx[i]], entry.DiscreteRowVal[i])) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    readsOut = entry.ExactReads;
                    hitEntryOut = &entry;
                    return entry.Completed != 0U;
                }
            }
            // Cache miss: decode all PerInstance attributes for the CPU evaluator.
            if (!collectAllAttrs(draw, drawReads.MovaAttrMask, attrs)) {
                return false;
            }
        }

        std::array<bool, 16> bools{};
        for (size_t i = 0; i < 16U; ++i) {
            bools[i] = ((boolMask >> i) & 1U) != 0U;
        }
        PicaVertexProgramCpuInput cpuIn{};
        cpuIn.Program = *prog.ProgramWords;
        cpuIn.Swizzles = *prog.SwizzleWords;
        const uint64_t progId = TemporalProgramCpuIdentity(prog);
        cpuIn.ProgramIdentity = progId;
        cpuIn.SwizzleIdentity = progId;
        cpuIn.FloatUniforms = &draw.VertexShader.Uniforms.Floats;
        cpuIn.IntegerUniforms = &ints;
        cpuIn.BooleanUniforms = &bools;
        cpuIn.EntryPoint = prog.MainOffset;
        readsOut = {0ULL, 0ULL};
        cpuIn.FloatUniformReads = &readsOut;
        PicaVertexProgramCpuTaint taint{};
        if (cacheable || useIndexedOnly) {
            cpuIn.Taint = &taint;
        }
        if (useIndexedOnly) {
            cpuIn.IndexedBranchFilterActive = true;
            cpuIn.IndexedBranchPcs = drawReads.IndexedBranchPcs.data();
            cpuIn.IndexedBranchPcCount = drawReads.IndexedBranchCount;
        }
        const bool completed = EvaluatePicaVertexProgramOnCpu(cpuIn, attrs).Completed;
        if (useIndexedOnly) {
            readsOut = taint.IndexedRead;
        }

        if (cacheable && cacheSet != nullptr) {
            const auto& keyDisc = useIndexedOnly ? taint.MovaDiscrete : taint.Discrete;
            uint8_t discIndices[ConstantIndexedReadsCacheEntry::kMaxDiscreteRows];
            uint8_t discCount = 0U;
            bool discFits = true;
            for (size_t w = 0U; w < 2U && discFits; ++w) {
                uint64_t bits = keyDisc[w];
                if (w == 1U) bits &= (uint64_t{1} << 32U) - 1U;
                while (bits != 0U) {
                    if (discCount >= ConstantIndexedReadsCacheEntry::kMaxDiscreteRows) {
                        discFits = false;
                        break;
                    }
                    const uint8_t row =
                        static_cast<uint8_t>(w * 64U + static_cast<size_t>(std::countr_zero(bits)));
                    discIndices[discCount++] = row;
                    bits &= bits - 1U;
                }
            }
            if (discFits) {
                uint8_t victim = cacheSet->NextEvict;
                for (uint8_t way = 0U; way < ConstantIndexedReadsCacheSet::kWays; ++way) {
                    if (cacheSet->Ways[way].Valid == 0U) {
                        victim = way;
                        break;
                    }
                }
                cacheSet->NextEvict =
                    static_cast<uint8_t>((victim + 1U) & (ConstantIndexedReadsCacheSet::kWays - 1U));
                auto& dst = cacheSet->Ways[victim];
                dst.ProgramWords = prog.ProgramWords;
                dst.SwizzleWords = prog.SwizzleWords;
                dst.MainOffset = prog.MainOffset;
                dst.BooleanMask = boolMask;
                dst.DiscreteAttrMask = keyAttrMask;
                dst.AttrCount = attrCount;
                dst.DiscreteRowCount = discCount;
                dst.Valid = 1U;
                dst.Completed = completed ? 1U : 0U;
                dst.IndexedOnly = indexedOnlyFlag;
                dst.Integers = ints;
                for (uint8_t i = 0U; i < attrCount; ++i) {
                    dst.AttrIdx[i] = attrIndices[i];
                    dst.AttrVal[i] = attrs[attrIndices[i]];
                }
                const auto& floats = draw.VertexShader.Uniforms.Floats;
                for (uint8_t i = 0U; i < discCount; ++i) {
                    dst.DiscreteRowIdx[i] = discIndices[i];
                    dst.DiscreteRowVal[i] = floats[discIndices[i]];
                }
                dst.ExactReads = readsOut;
                hitEntryOut = &dst;
            }
        }
        return completed;
    };

    RowMask curExact{};
    const ConstantIndexedReadsCacheEntry* curEntry = nullptr;
    if (!evalOne(current, currentReads, curExact, curEntry)) {
        return false;
    }
    // Fast verification for `previous`: when both steps share the same shader
    // variant, booleans, and integers, verify `previous` directly against
    // `curEntry` without hashing or scanning the cache a second time.
    if (sameVariant && curEntry != nullptr &&
        previous.VertexShader.Uniforms.Integers == current.VertexShader.Uniforms.Integers) {
        std::array<std::array<float, 4>, 16> prevDiscrete;
        if (!collectDiscreteAttrs(previous, prevReads.MovaAttrMask, curEntry->DiscreteAttrMask, prevDiscrete)) {
            return false;
        }
        bool sameAsCur = true;
        for (uint8_t i = 0U; i < curEntry->AttrCount; ++i) {
            if (!SameFloatRowBits(prevDiscrete[curEntry->AttrIdx[i]], curEntry->AttrVal[i])) {
                sameAsCur = false;
                break;
            }
        }
        if (sameAsCur) {
            const auto& prevFloats = previous.VertexShader.Uniforms.Floats;
            for (uint8_t i = 0U; i < curEntry->DiscreteRowCount; ++i) {
                if (!SameFloatRowBits(prevFloats[curEntry->DiscreteRowIdx[i]], curEntry->DiscreteRowVal[i])) {
                    sameAsCur = false;
                    break;
                }
            }
        }
        if (sameAsCur) [[likely]] {
            exactReadsOut = curExact;
            return true;
        }
    }
    RowMask prevExact{};
    const ConstantIndexedReadsCacheEntry* prevEntry = nullptr;
    if (!evalOne(previous, prevReads, prevExact, prevEntry) || curExact != prevExact) {
        return false;
    }
    exactReadsOut = curExact;
    return true;
}

// Exact bitmask of 3-row bone palette slots actually referenced by the draw's
// vertices when the vertex program exposes typed Hooks.Skeleton + Surface
// BoneIndexScale metadata. Returns 0 when unavailable or inconsistent so the
// caller falls back to full contiguous palette scanning.
// Prevents stale bone matrices left behind in unused trailing slots by prior
// draws (e.g. stacked Paragoombas sharing an NW4C palette) from poisoning the
// consensus root vote or forcing an entire valid palette back to linear lerp.
struct SkeletonSlotsMemoEntry {
    std::shared_ptr<const std::vector<uint8_t>> PrevBytes;
    std::shared_ptr<const std::vector<uint8_t>> CurBytes;
    std::shared_ptr<const std::vector<uint8_t>> Indices;
    std::array<uint64_t, 8> Layout{};
    uint32_t ScaleBits = 0U;
    uint16_t BaseAndMask = 0U;
    uint32_t Result = 0U;
    bool Valid = false;
};

uint32_t ComputeSkeletonPaletteVertexSlots(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    const Sm3dlPicaVulkanVertexAttribute& left,
    const Sm3dlPicaVulkanVertexAttribute& right,
    size_t base, float indexScale, uint8_t activeMask) noexcept {
    VisualAttributeReader from, to;
    if (!from.Bind(previous, left) || !to.Bind(current, right) || current.VertexCount == 0U) return 0U;
    const size_t indexSize = current.IndicesAre16Bit ? 2U : 1U;
    const uint8_t* indexBytes = nullptr;
    if (current.Indexed) {
        const auto indices = current.ResolvedIndexBytes();
        if (indices.size() < size_t(current.VertexCount) * indexSize) return 0U;
        indexBytes = indices.data();
    }
    const bool indexed = current.Indexed;
    const int64_t baseVertex = current.BaseVertex;
    const size_t vertexCount = current.VertexCount;
    uint32_t mask = 0U;
    const auto recordBone = [&](float rawIdx) noexcept -> bool {
        const float off = rawIdx * indexScale;
        if (!std::isfinite(off) || off < 0.0F || off > 95.0F) return false;
        const size_t offInt = static_cast<size_t>(off);
        if (static_cast<float>(offInt) != off || (offInt % 3U) != 0U) return false;
        const size_t slot = offInt / 3U;
        if (slot >= 32U || base + offInt + 3U > 0x56U) return false;
        mask |= uint32_t{1U} << slot;
        return true;
    };
    if (!from.PerInstance && !to.PerInstance && from.Format == to.Format &&
        (from.Format == Sm3dlPicaVertexFormat::UnsignedByte ||
         from.Format == Sm3dlPicaVertexFormat::SignedByte)) {
        const size_t minRecords = std::min(from.Records, to.Records);
        const uint8_t* const fromBase = from.Bytes + from.Offset;
        const uint8_t* const toBase = to.Bytes + to.Offset;
        const size_t fromStride = from.Stride;
        const size_t toStride = to.Stride;
        const bool sameStream = (fromBase == toBase && fromStride == toStride);
        const bool isSigned = (from.Format == Sm3dlPicaVertexFormat::SignedByte);
        auto checkVertex = [&](size_t v) noexcept -> bool {
            const uint8_t* tp = toBase + v * toStride;
            const uint8_t* fp = sameStream ? tp : (fromBase + v * fromStride);
            for (uint8_t bits = activeMask; bits != 0U; bits &= bits - 1U) {
                const size_t c = static_cast<size_t>(std::countr_zero(bits));
                if (!sameStream && fp[c] != tp[c]) return false;
                const float val = isSigned ? static_cast<float>(static_cast<int8_t>(tp[c]))
                                           : static_cast<float>(tp[c]);
                if (!recordBone(val)) return false;
            }
            return true;
        };
        if (!indexed) {
            if (vertexCount > minRecords) return 0U;
            for (size_t i = 0U; i < vertexCount; ++i) {
                if (!checkVertex(i)) return 0U;
            }
        } else if (indexSize == 2U) {
            for (size_t i = 0U; i < vertexCount; ++i) {
                uint16_t raw = 0U;
                std::memcpy(&raw, indexBytes + i * 2U, 2U);
                const int64_t v = static_cast<int64_t>(raw) + baseVertex;
                if (v < 0 || static_cast<size_t>(v) >= minRecords ||
                    !checkVertex(static_cast<size_t>(v))) {
                    return 0U;
                }
            }
        } else {
            for (size_t i = 0U; i < vertexCount; ++i) {
                const int64_t v = static_cast<int64_t>(indexBytes[i]) + baseVertex;
                if (v < 0 || static_cast<size_t>(v) >= minRecords ||
                    !checkVertex(static_cast<size_t>(v))) {
                    return 0U;
                }
            }
        }
        return mask;
    }
    for (size_t i = 0U; i < vertexCount; ++i) {
        int64_t v = static_cast<int64_t>(i);
        if (indexed) {
            v = indexBytes[i * indexSize];
            if (indexSize == 2U) v |= int64_t(indexBytes[i * indexSize + 1U]) << 8;
            v += baseVertex;
        }
        if (v < 0) return 0U;
        for (uint8_t bits = activeMask; bits != 0U; bits &= bits - 1U) {
            const size_t c = static_cast<size_t>(std::countr_zero(bits));
            float a = 0.0F, b = 0.0F;
            if (!from.Read(size_t(v), c, a) || !to.Read(size_t(v), c, b) || a != b ||
                !recordBone(b)) {
                return 0U;
            }
        }
    }
    return mask;
}

uint32_t SkeletonPaletteVertexSlots(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current,
    size_t base) noexcept {
    const auto& prevProg = previous.VertexShader.TemporalProgram;
    const auto& curProg = current.VertexShader.TemporalProgram;
    if (!prevProg || !curProg) return 0U;
    const auto& skel = curProg->Hooks.Skeleton;
    const auto& surf = curProg->Hooks.Surface;
    if (!skel.Available() || prevProg->Hooks.Skeleton != skel ||
        skel.EnableBooleanUniform >= 16U ||
        !surf.BoneIndexScale.Available() ||
        prevProg->Hooks.Surface.BoneIndexScale != surf.BoneIndexScale ||
        skel.PaletteFirstUniform != base) {
        return 0U;
    }
    const auto& prevU = previous.VertexShader.Uniforms;
    const auto& curU = current.VertexShader.Uniforms;
    const uint32_t enableBit = 1U << skel.EnableBooleanUniform;
    if ((prevU.BooleanMask & enableBit) == 0U || (curU.BooleanMask & enableBit) == 0U) {
        return 0U;
    }
    const bool multiPrev = skel.MultipleInfluenceBooleanUniform < 16U &&
                           (prevU.BooleanMask & (1U << skel.MultipleInfluenceBooleanUniform)) != 0U;
    const bool multiCur = skel.MultipleInfluenceBooleanUniform < 16U &&
                          (curU.BooleanMask & (1U << skel.MultipleInfluenceBooleanUniform)) != 0U;
    if (multiPrev != multiCur) return 0U;
    const float prevScale = prevU.Floats[surf.BoneIndexScale.Uniform][surf.BoneIndexScale.Component];
    const float curScale = curU.Floats[surf.BoneIndexScale.Uniform][surf.BoneIndexScale.Component];
    if (!std::isfinite(curScale) || !(curScale > 0.0F) || prevScale != curScale) return 0U;

    uint8_t activeMask = 1U;
    if (multiCur) {
        const uint8_t maxInf = std::min<uint8_t>(4U, skel.MaximumInfluences);
        if (maxInf >= 2U) activeMask |= 2U;
        for (uint8_t i = 2U; i < maxInf; ++i) {
            if (surf.InfluenceCount.Available() &&
                surf.AdditionalInfluenceThresholds[i - 2U].Available()) {
                const float cPrev = prevU.Floats[surf.InfluenceCount.Uniform][surf.InfluenceCount.Component];
                const float cCur = curU.Floats[surf.InfluenceCount.Uniform][surf.InfluenceCount.Component];
                const auto& thr = surf.AdditionalInfluenceThresholds[i - 2U];
                const float tPrev = prevU.Floats[thr.Uniform][thr.Component];
                const float tCur = curU.Floats[thr.Uniform][thr.Component];
                if (!std::isfinite(cCur) || !std::isfinite(tCur) || cPrev != cCur || tPrev != tCur) {
                    return 0U;
                }
                if (tCur <= cCur) activeMask |= static_cast<uint8_t>(1U << i);
            } else {
                activeMask |= static_cast<uint8_t>(1U << i);
            }
        }
    }
    const auto findAttr = [](const Sm3dlPicaVulkanDrawPlan& plan, uint8_t loc) noexcept
        -> const Sm3dlPicaVulkanVertexAttribute* {
        for (const auto& a : plan.VertexAttributes) {
            if (a.Location == loc) return &a;
        }
        return nullptr;
    };
    const auto* left = findAttr(previous, skel.BoneIndexInputRegister);
    const auto* right = findAttr(current, skel.BoneIndexInputRegister);
    const uint8_t maxBit = static_cast<uint8_t>(32U - std::countl_zero(uint32_t{activeMask}));
    if (left == nullptr || right == nullptr ||
        left->ComponentCount < maxBit || right->ComponentCount < maxBit ||
        current.VertexCount == 0U || previous.VertexCount != current.VertexCount ||
        previous.Indexed != current.Indexed || previous.BaseVertex != current.BaseVertex ||
        previous.IndicesAre16Bit != current.IndicesAre16Bit || !EqualIndexBytes(previous, current)) {
        return 0U;
    }

    const auto* prevBinding = FindVertexBinding(previous, left->Binding);
    const auto* curBinding = FindVertexBinding(current, right->Binding);
    const bool canMemo = prevBinding != nullptr && curBinding != nullptr &&
                         prevBinding->SharedBytes != nullptr && curBinding->SharedBytes != nullptr &&
                         (!current.Indexed || current.SharedIndexBytes != nullptr);
    if (!canMemo) {
        return ComputeSkeletonPaletteVertexSlots(previous, current, *left, *right, base, curScale, activeMask);
    }
    const auto layout = CmbSlotsLayout(*prevBinding, *left, *curBinding, *right, current, maxBit);
    const uint32_t scaleBits = std::bit_cast<uint32_t>(curScale);
    const uint16_t baseAndMask = static_cast<uint16_t>((base << 8U) | activeMask);
    const auto* prevPtr = prevBinding->SharedBytes.get();
    const auto* curPtr = curBinding->SharedBytes.get();
    const auto* idxPtr = current.Indexed ? current.SharedIndexBytes.get() : nullptr;
    uint64_t hash = HashCmbSlotsKey(prevPtr, curPtr, idxPtr, layout);
    hash ^= (uint64_t{scaleBits} << 16U) | uint64_t{baseAndMask};
    hash *= 0x9E3779B97F4A7C15ULL;
    constexpr size_t kCacheSize = 64U;
    thread_local std::array<SkeletonSlotsMemoEntry, kCacheSize> cache{};
    auto& slot = cache[(hash >> 32U) & (kCacheSize - 1U)];
    if (slot.Valid && slot.PrevBytes.get() == prevPtr && slot.CurBytes.get() == curPtr &&
        slot.Indices.get() == idxPtr && slot.Layout == layout &&
        slot.ScaleBits == scaleBits && slot.BaseAndMask == baseAndMask) {
        return slot.Result;
    }
    const uint32_t result =
        ComputeSkeletonPaletteVertexSlots(previous, current, *left, *right, base, curScale, activeMask);
    slot.PrevBytes = prevBinding->SharedBytes;
    slot.CurBytes = curBinding->SharedBytes;
    slot.Indices = current.Indexed ? current.SharedIndexBytes : nullptr;
    slot.Layout = layout;
    slot.ScaleBits = scaleBits;
    slot.BaseAndMask = baseAndMask;
    slot.Result = result;
    slot.Valid = true;
    return result;
}

void ApplyRigidUniformMatrixGroups(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaVertexUniformState& vertexUniforms,
    const std::array<bool, 96>* leadMoves,
    const std::array<uint64_t, 2>* changedRows = nullptr) {
    if (!RigidMatrixBlendEnabled()) return;
    if (!(alpha > 0.0F) || alpha == 1.0F) return;
    const auto& program = current.VertexShader.TemporalProgram;
    if (!program || !program->UsesWorldProjectionRows) return;

    constexpr size_t kRows = 0x56U;
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    if (before.size() < kRows || after.size() < kRows ||
        vertexUniforms.Floats.size() < kRows) {
        return;
    }

    const DrawUniformReads reads = UniformReadsByDraw(current);
    // Restrict masks to rows [0, kRows) = [0, 86): word 0 holds [0..63], word 1 holds [64..85].
    constexpr uint64_t kHighMask = (uint64_t{1} << (kRows - 64U)) - 1U;
    const uint64_t direct0 = reads.Direct[0];
    const uint64_t direct1 = reads.Direct[1] & kHighMask;
    const uint64_t indexed0 = reads.Indexed[0];
    const uint64_t indexed1 = reads.Indexed[1] & kHighMask;
    // WalkProgramRows sets reads.Direct for every read (including indexed base
    // rows like c25..c27). Separate strictly-direct rows so a palette base does
    // not terminate its own scan or get individually re-blended after rollback.
    const uint64_t directOnly0 = direct0 & ~indexed0;
    const uint64_t directOnly1 = direct1 & ~indexed1;
    const bool hasDirect = (direct0 | direct1) != 0U;
    const bool hasIndexed = (indexed0 | indexed1) != 0U;
    const auto maskBit = [](uint64_t w0, uint64_t w1, size_t row) noexcept {
        return ((((row < 64U) ? w0 : w1) >> (row & 63U)) & 1U) != 0U;
    };

    uint64_t handled0 = 0U;
    uint64_t handled1 = 0U;
    const auto isHandled = [&](size_t row) noexcept {
        return maskBit(handled0, handled1, row);
    };
    const auto isFree3 = [&](size_t start) noexcept {
        if (start + 3U > kRows) return false;
        if (start <= 61U) [[likely]] return (handled0 & (uint64_t{7} << start)) == 0U;
        if (start >= 64U) return (handled1 & (uint64_t{7} << (start - 64U))) == 0U;
        const uint64_t lowMask = uint64_t{7} << start;
        const uint64_t highMask = uint64_t{7} >> (64U - start);
        return ((handled0 & lowMask) | (handled1 & highMask)) == 0U;
    };
    const auto markHandled3 = [&](size_t start) noexcept {
        if (start <= 61U) [[likely]] {
            handled0 |= uint64_t{7} << start;
        } else if (start >= 64U) {
            handled1 |= uint64_t{7} << (start - 64U);
        } else {
            handled0 |= uint64_t{7} << start;
            handled1 |= uint64_t{7} >> (64U - start);
        }
    };
    const uint32_t alphaBits = std::bit_cast<uint32_t>(alpha);
    const auto processDirectGroup = [&](size_t start) noexcept -> bool {
        if (!isFree3(start)) return false;
        const bool changed = !Rows3Equal(&before[start], &after[start]);
        if (!changed) {
            if (IsRigidTransform3x3(&before[start])) {
                markHandled3(start);
                return true;
            }
            return false;
        }
        if (leadMoves != nullptr &&
            !((*leadMoves)[start] && (*leadMoves)[start + 1U] &&
              (*leadMoves)[start + 2U])) {
            if (IsRigidTransform3x3(&before[start]) &&
                IsRigidTransform3x3(&after[start])) {
                markHandled3(start);
                return true;
            }
            return false;
        }
        if (InterpolateRigidTransform3x4Cached(&before[start], &after[start], alpha, alphaBits,
                                               &vertexUniforms.Floats[start])) {
            markHandled3(start);
            return true;
        }
        return false;
    };

    // Process one contiguous 3-row bone palette atomically with guarded
    // root-relative blending: when the first valid bone M_0 is strictly rigid,
    // isotropic with |det| near 1 and stable scale at both steps, rotates by
    // at least ~6 degrees and does not jump (MeasurePairMove rules), every
    // other changed bone M_i is blended in M_0's frame R_i = inv(M_0) * M_i
    // and composed back as blend(M_0) * blend(R_i) so limbs turning around the
    // body follow the arc instead of cutting across the chord (B37). If any
    // child bone turns more than 90 degrees or jumps relative to M_0, or fails
    // relative decomposition, the entire palette falls back atomically to the
    // per-bone rigid/polar blend; if any active changed bone fails that too,
    // the entire palette stays on the linear row blend.
    struct PendingBoneWrite {
        size_t Start;
        std::array<std::array<float, 4>, 3> Rows;
    };
    enum class PreScanSlotKind : uint8_t {
        Unreferenced,
        UnchangedValid,
        UnchangedGap,
        UnchangedStopEarly,
        ChangedTightColRigid,
        ChangedRowRigid,
        ChangedPolarOnly,
        ChangedSlowFallback,
        ChangedFailed,
    };
    struct PreScanSlot {
        PreScanSlotKind Kind;
        bool Reflected;
        float Qa[4];
        float Qb[4];
        float ScaleA[3];
        float ScaleB[3];
        float TransA[3];
        float TransB[3];
    };
    const auto blendBone3x4 = [&](const std::array<float, 4>* a,
                                  const std::array<float, 4>* b,
                                  std::array<std::array<float, 4>, 3>& out,
                                  float* absQuatDotOut = nullptr) noexcept -> bool {
        if (Rows3Equal(a, b)) {
            if (!IsValidTransform3x4(a)) {
                return false;
            }
            out[0] = a[0];
            out[1] = a[1];
            out[2] = a[2];
            if (absQuatDotOut != nullptr) {
                *absQuatDotOut = 1.0F;
            }
            return true;
        }
        if (InterpolateRigidTransform3x4(a, b, alpha, out.data(), absQuatDotOut)) {
            return true;
        }
        return InterpolatePolarTransform3x4(a, b, alpha, out, absQuatDotOut);
    };
    const auto runPaletteScan = [&](size_t base, size_t limitEnd, bool allowRootRelative,
                                    uint32_t referencedSlotMask,
                                    std::array<PreScanSlot, 32>& preSlots,
                                    size_t& preScannedCount,
                                    std::array<PendingBoneWrite, 32>& pendingWrites,
                                    size_t& pendingCount,
                                    std::array<size_t, 32>& paletteSlots,
                                    size_t& paletteSlotCount,
                                    bool& sawAnyValidBone,
                                    bool& paletteFailed,
                                    bool& rootRelativeRejected,
                                    size_t& inspectedEndOut,
                                    bool& stoppedEarlyOut,
                                    bool& usedCameraViewOut) noexcept {
        pendingCount = 0U;
        paletteSlotCount = 0U;
        sawAnyValidBone = false;
        paletteFailed = false;
        rootRelativeRejected = false;
        inspectedEndOut = base;
        stoppedEarlyOut = false;
        bool everSawUnchangedGap = false;
        size_t safePendingCount = 0U;
        size_t safePaletteSlotCount = 0U;
        bool rootRelativeActive = false;
        size_t rootStart = limitEnd;
        double rootInvBefore[3][4];
        double rootInvAfter[3][4];
        std::array<std::array<float, 4>, 3> rootBlended{};

        // cos(6 deg): root turned >= 12 deg; cos(45 deg): relative turn <= 90 deg.
        constexpr float kMaxRootQuatDotForRootRel = 0.9945219F;
        constexpr float kMinRelativeQuatDot = 0.70710678F;
        constexpr float kMaxRelativeTranslationJump = 120.0F;
        constexpr float kMinRelRotationGain = 1.0e-4F;

        const auto computeDeltaQuat = [](const float qa[4], const float qb[4], float out[4]) noexcept {
            // out = qb * conj(qa) in (x, y, z, w) convention; |out[3]| = |dot(qa, qb)|.
            out[0] = -qb[3] * qa[0] + qb[0] * qa[3] - qb[1] * qa[2] + qb[2] * qa[1];
            out[1] = -qb[3] * qa[1] + qb[0] * qa[2] + qb[1] * qa[3] - qb[2] * qa[0];
            out[2] = -qb[3] * qa[2] - qb[0] * qa[1] + qb[1] * qa[0] + qb[2] * qa[3];
            out[3] = qb[3] * qa[3] + qb[0] * qa[0] + qb[1] * qa[1] + qb[2] * qa[2];
        };

        // Pre-scan the active palette segment to pick a consensus root instead
        // of hardcoding Slot 0 (which is a swinging thigh/arm on some rigs).
        // Cache each slot's classification and rigid decomposition in preSlots
        // so Pass 2 (and any root-relative fallback retry) writes blended bones
        // directly without decomposing every bone a second time.
        if (allowRootRelative && limitEnd >= base + 6U) {
            preScannedCount = 0U;
            struct CandidateSlot {
                size_t Start = 0U;
                size_t PreSlotIdx = 0U;
                bool Changed = false;
                bool ValidRigidRoot = false;
                float Delta[4] = {0.0F, 0.0F, 0.0F, 1.0F};
                float WorldDot = 1.0F;
            };
            std::array<CandidateSlot, 32> candidates{};
            size_t candidateCount = 0U;
            size_t safeCandidateCount = 0U;
            bool preSawAnyValid = false;
            bool preEverSawGap = false;
            bool preFailed = false;

            for (size_t start = base, slotIdx = 0U; start + 3U <= limitEnd; start += 3U, ++slotIdx) {
                if (start + 3U > inspectedEndOut) inspectedEndOut = start + 3U;
                const size_t psIdx = preScannedCount++;
                PreScanSlot& ps = preSlots[psIdx];
                if (referencedSlotMask != 0U &&
                    (slotIdx >= 32U || (referencedSlotMask & (uint32_t{1U} << slotIdx)) == 0U)) {
                    ps.Kind = PreScanSlotKind::Unreferenced;
                    continue;
                }
                const bool changed = !Rows3Equal(&before[start], &after[start]);
                if (!changed) {
                    if (!HasZeroRow3x3(&before[start]) && IsValidTransform3x4(&before[start])) {
                        ps.Kind = PreScanSlotKind::UnchangedValid;
                        candidates[candidateCount++] = {start, psIdx, false, false, {0.0F, 0.0F, 0.0F, 1.0F}, 1.0F};
                        preSawAnyValid = true;
                        continue;
                    }
                    if (preSawAnyValid) {
                        ps.Kind = PreScanSlotKind::UnchangedGap;
                        safeCandidateCount = candidateCount;
                        preEverSawGap = true;
                        continue;
                    }
                    ps.Kind = PreScanSlotKind::UnchangedStopEarly;
                    break;
                }
                DecomposedRigid3x4 dA, dB;
                float cosA = 1.0F, cosB = 1.0F;
                const bool colOkA = TryDecomposeRigid3x4<true>(&before[start], dA, cosA);
                bool colOk = false;
                bool colSame3x3Tight = false;
                if (colOkA && cosA == 0.0F && Matrix3x3RowsEqual(&before[start], &after[start])) {
                    const float n0 = after[start][0] * after[start][0] +
                                     after[start + 1U][0] * after[start + 1U][0] +
                                     after[start + 2U][0] * after[start + 2U][0];
                    const float n1 = after[start][1] * after[start][1] +
                                     after[start + 1U][1] * after[start + 1U][1] +
                                     after[start + 2U][1] * after[start + 2U][1];
                    const float n2 = after[start][2] * after[start][2] +
                                     after[start + 1U][2] * after[start + 1U][2] +
                                     after[start + 2U][2] * after[start + 2U][2];
                    const float tSqB = after[start][3] * after[start][3] +
                                       after[start + 1U][3] * after[start + 1U][3] +
                                       after[start + 2U][3] * after[start + 2U][3];
                    if ((n0 + n1 + n2 + tSqB) < 1.0e36F) [[likely]] {
                        colOk = true;
                        colSame3x3Tight = true;
                        cosB = 0.0F;
                        dB.Scale[0] = dA.Scale[0];
                        dB.Scale[1] = dA.Scale[1];
                        dB.Scale[2] = dA.Scale[2];
                        dB.Translation[0] = after[start][3];
                        dB.Translation[1] = after[start + 1U][3];
                        dB.Translation[2] = after[start + 2U][3];
                        dB.Reflected = dA.Reflected;
                    }
                } else if (colOkA) {
                    colOk = TryDecomposeRigid3x4<true>(&after[start], dB, cosB);
                }
                if (colOk && cosA == 0.0F && cosB == 0.0F && dA.Reflected == dB.Reflected) [[likely]] {
                    float qa[4], qb[4], delta[4];
                    MatrixToQuaternion(dA.R, qa[0], qa[1], qa[2], qa[3]);
                    if (colSame3x3Tight) {
                        qb[0] = qa[0]; qb[1] = qa[1]; qb[2] = qa[2]; qb[3] = qa[3];
                    } else {
                        MatrixToQuaternion(dB.R, qb[0], qb[1], qb[2], qb[3]);
                    }
                    ps.Kind = PreScanSlotKind::ChangedTightColRigid;
                    ps.Reflected = dA.Reflected;
                    std::memcpy(ps.Qa, qa, sizeof(qa));
                    std::memcpy(ps.Qb, qb, sizeof(qb));
                    std::memcpy(ps.ScaleA, dA.Scale, sizeof(dA.Scale));
                    std::memcpy(ps.ScaleB, dB.Scale, sizeof(dB.Scale));
                    std::memcpy(ps.TransA, dA.Translation, sizeof(dA.Translation));
                    std::memcpy(ps.TransB, dB.Translation, sizeof(dB.Translation));
                    computeDeltaQuat(qa, qb, delta);
                    const bool rootEligible =
                        IsRigidRootScaleEligible(dA.Reflected, dA.Scale, dB.Reflected, dB.Scale);
                    candidates[candidateCount++] = {start, psIdx, true, rootEligible,
                                                    {delta[0], delta[1], delta[2], delta[3]},
                                                    std::fabs(delta[3])};
                    preSawAnyValid = true;
                    continue;
                }
                bool extracted = false;
                float qa[4], qb[4];
                if (colOk && dA.Reflected == dB.Reflected) {
                    MatrixToQuaternion(dA.R, qa[0], qa[1], qa[2], qa[3]);
                    MatrixToQuaternion(dB.R, qb[0], qb[1], qb[2], qb[3]);
                    ps.Kind = PreScanSlotKind::ChangedSlowFallback;
                    extracted = true;
                } else {
                    DecomposedRigid3x4 rA, rB;
                    float rCosA = 1.0F, rCosB = 1.0F;
                    const bool rowOk = TryDecomposeRigid3x4<false>(&before[start], rA, rCosA) &&
                                       TryDecomposeRigid3x4<false>(&after[start], rB, rCosB);
                    if (rowOk && rA.Reflected == rB.Reflected) {
                        MatrixToQuaternion(rA.R, qa[0], qa[1], qa[2], qa[3]);
                        MatrixToQuaternion(rB.R, qb[0], qb[1], qb[2], qb[3]);
                        if (!colOk) {
                            ps.Kind = PreScanSlotKind::ChangedRowRigid;
                            ps.Reflected = rA.Reflected;
                            std::memcpy(ps.Qa, qa, sizeof(qa));
                            std::memcpy(ps.Qb, qb, sizeof(qb));
                            std::memcpy(ps.ScaleA, rA.Scale, sizeof(rA.Scale));
                            std::memcpy(ps.ScaleB, rB.Scale, sizeof(rB.Scale));
                            std::memcpy(ps.TransA, rA.Translation, sizeof(rA.Translation));
                            std::memcpy(ps.TransB, rB.Translation, sizeof(rB.Translation));
                        } else {
                            ps.Kind = PreScanSlotKind::ChangedSlowFallback;
                        }
                        extracted = true;
                    } else if (!HasZeroRow3x3(&before[start]) && !HasZeroRow3x3(&after[start]) &&
                               Rows3AllPlain(&before[start]) && Rows3AllPlain(&after[start])) {
                        const CachedPolar3x3Entry& ea = LookupPolar3x3Cached(&before[start]);
                        if (ea.Status == 1U) {
                            const CachedPolar3x3Entry& eb = LookupPolar3x3Cached(&after[start], &ea);
                            if (eb.Status == 1U && ea.Reflected == eb.Reflected) {
                                std::memcpy(qa, ea.Q, sizeof(qa));
                                std::memcpy(qb, eb.Q, sizeof(qb));
                                ps.Kind = (!colOk && !rowOk)
                                              ? PreScanSlotKind::ChangedPolarOnly
                                              : PreScanSlotKind::ChangedSlowFallback;
                                extracted = true;
                            }
                        }
                    }
                }
                if (extracted) {
                    float delta[4];
                    computeDeltaQuat(qa, qb, delta);
                    candidates[candidateCount++] = {start, psIdx, true, false,
                                                    {delta[0], delta[1], delta[2], delta[3]},
                                                    std::fabs(delta[3])};
                    preSawAnyValid = true;
                    continue;
                }
                ps.Kind = PreScanSlotKind::ChangedFailed;
                if (preEverSawGap) {
                    candidateCount = safeCandidateCount;
                    break;
                }
                preFailed = true;
                break;
            }

            if (!preFailed && candidateCount >= 2U) {
                size_t bestIdx = candidateCount;
                float bestDot = -1.0F;
                float bestConsensus = -1.0F;
                const auto consensusOf = [&](size_t idx) noexcept {
                    float sum = 0.0F;
                    const float* di = candidates[idx].Delta;
                    for (size_t j = 0U; j < candidateCount; ++j) {
                        if (j == idx) continue;
                        const float* dj = candidates[j].Delta;
                        sum += std::fabs(di[0] * dj[0] + di[1] * dj[1] +
                                         di[2] * dj[2] + di[3] * dj[3]);
                    }
                    return sum;
                };
                for (size_t i = 0U; i < candidateCount; ++i) {
                    if (!candidates[i].Changed) continue;
                    const float d = candidates[i].WorldDot;
                    if (bestIdx == candidateCount || d > bestDot + 1.0e-4F) {
                        bestIdx = i;
                        bestDot = d;
                        bestConsensus = -1.0F;
                    } else if (std::fabs(d - bestDot) <= 1.0e-4F) {
                        if (candidates[i].ValidRigidRoot != candidates[bestIdx].ValidRigidRoot) {
                            if (candidates[i].ValidRigidRoot) {
                                bestIdx = i;
                                bestDot = d;
                                bestConsensus = -1.0F;
                            }
                        } else if (candidates[i].ValidRigidRoot) {
                            if (bestConsensus < 0.0F) bestConsensus = consensusOf(bestIdx);
                            const float c = consensusOf(i);
                            if (c > bestConsensus + 1.0e-4F) {
                                bestIdx = i;
                                bestDot = d;
                                bestConsensus = c;
                            }
                        }
                    }
                }
                if (bestIdx < candidateCount &&
                    candidates[bestIdx].ValidRigidRoot &&
                    candidates[bestIdx].WorldDot <= kMaxRootQuatDotForRootRel) {
                    const auto& chosen = candidates[bestIdx];
                    size_t reducedCount = 0U;
                    const size_t otherCount = candidateCount - 1U;
                    const float* dr = chosen.Delta;
                    for (size_t j = 0U; j < candidateCount; ++j) {
                        if (j == bestIdx) continue;
                        const float* dj = candidates[j].Delta;
                        const float relDot = std::fabs(dr[0] * dj[0] + dr[1] * dj[1] +
                                                       dr[2] * dj[2] + dr[3] * dj[3]);
                        if (relDot > candidates[j].WorldDot + kMinRelRotationGain) {
                            ++reducedCount;
                        }
                    }
                    if (reducedCount > otherCount / 2U) {
                        const PreScanSlot& rps = preSlots[chosen.PreSlotIdx];
                        if (!RootPlaceJumps(before, after, chosen.Start, usedCameraViewOut) &&
                            TryInvertAffine3x4(&before[chosen.Start], rootInvBefore) &&
                            TryInvertAffine3x4(&after[chosen.Start], rootInvAfter) &&
                            BlendQuatScaleRigid3x4<true>(
                                rps.Qa, rps.ScaleA, rps.TransA, rps.Reflected,
                                rps.Qb, rps.ScaleB, rps.TransB, rps.Reflected,
                                alpha, rootBlended.data())) {
                            rootStart = chosen.Start;
                            rootRelativeActive = true;
                        }
                    }
                }
            }
        }

        for (size_t start = base, slotIdx = 0U; start + 3U <= limitEnd; start += 3U, ++slotIdx) {
            if (start + 3U > inspectedEndOut) inspectedEndOut = start + 3U;
            if (referencedSlotMask != 0U &&
                (slotIdx >= 32U || (referencedSlotMask & (uint32_t{1U} << slotIdx)) == 0U)) {
                continue;
            }
            const PreScanSlot* cached = (slotIdx < preScannedCount) ? &preSlots[slotIdx] : nullptr;
            if (cached != nullptr) {
                if (cached->Kind == PreScanSlotKind::Unreferenced) {
                    continue;
                }
                if (cached->Kind == PreScanSlotKind::UnchangedValid) {
                    paletteSlots[paletteSlotCount++] = start;
                    sawAnyValidBone = true;
                    continue;
                }
                if (cached->Kind == PreScanSlotKind::UnchangedGap) {
                    safePendingCount = pendingCount;
                    safePaletteSlotCount = paletteSlotCount;
                    everSawUnchangedGap = true;
                    continue;
                }
                if (cached->Kind == PreScanSlotKind::UnchangedStopEarly) {
                    stoppedEarlyOut = true;
                    break;
                }
            } else {
                const bool changed = !Rows3Equal(&before[start], &after[start]);
                if (!changed) {
                    if (!HasZeroRow3x3(&before[start]) && IsValidTransform3x4(&before[start])) {
                        paletteSlots[paletteSlotCount++] = start;
                        sawAnyValidBone = true;
                        continue;
                    }
                    if (sawAnyValidBone) {
                        // Unchanged non-transform slot (for example an unused zero
                        // slot like c70 after the active bones): checkpoint valid
                        // bones seen so far and keep scanning in case of a sparse
                        // palette. Any later failure drops only the trailing segment
                        // after this gap, never invalidating prior valid bones.
                        safePendingCount = pendingCount;
                        safePaletteSlotCount = paletteSlotCount;
                        everSawUnchangedGap = true;
                        continue;
                    }
                    stoppedEarlyOut = true;
                    break;
                }
            }

            auto& dstRows = pendingWrites[pendingCount].Rows;
            bool ok = false;
            if (rootRelativeActive) {
                if (start == rootStart) {
                    dstRows = rootBlended;
                    ok = true;
                } else {
                    std::array<std::array<float, 4>, 3> relBefore;
                    std::array<std::array<float, 4>, 3> relAfter;
                    std::array<std::array<float, 4>, 3> relBlended;
                    MultiplyAffine3x4(rootInvBefore, &before[start], relBefore);
                    MultiplyAffine3x4(rootInvAfter, &after[start], relAfter);
                    const float rdx = relAfter[0][3] - relBefore[0][3];
                    const float rdy = relAfter[1][3] - relBefore[1][3];
                    const float rdz = relAfter[2][3] - relBefore[2][3];
                    const float relTransSq = rdx * rdx + rdy * rdy + rdz * rdz;
                    float relDot = 0.0F;
                    if (PlainFloat(relTransSq) &&
                        relTransSq <= kMaxRelativeTranslationJump * kMaxRelativeTranslationJump &&
                        blendBone3x4(relBefore.data(), relAfter.data(), relBlended, &relDot) &&
                        relDot >= kMinRelativeQuatDot) {
                        ComposeAffine3x4(rootBlended, relBlended, dstRows);
                        ok = Rows3AllPlain(dstRows.data());
                    }
                    if (!ok) {
                        if (everSawUnchangedGap) {
                            pendingCount = safePendingCount;
                            paletteSlotCount = safePaletteSlotCount;
                            stoppedEarlyOut = true;
                            break;
                        }
                        // Reject root-relative for this entire palette and retry
                        // with the per-bone rigid/polar blend so a non-coherent
                        // child bone never mixes frames or reverts a valid palette.
                        rootRelativeRejected = true;
                        stoppedEarlyOut = true;
                        return;
                    }
                }
            } else if (cached != nullptr) {
                switch (cached->Kind) {
                case PreScanSlotKind::ChangedTightColRigid:
                    ok = BlendQuatScaleRigid3x4<true>(
                             cached->Qa, cached->ScaleA, cached->TransA, cached->Reflected,
                             cached->Qb, cached->ScaleB, cached->TransB, cached->Reflected,
                             alpha, dstRows.data()) ||
                         InterpolatePolarTransform3x4(&before[start], &after[start], alpha, dstRows);
                    break;
                case PreScanSlotKind::ChangedRowRigid:
                    ok = BlendQuatScaleRigid3x4<false>(
                             cached->Qa, cached->ScaleA, cached->TransA, cached->Reflected,
                             cached->Qb, cached->ScaleB, cached->TransB, cached->Reflected,
                             alpha, dstRows.data()) ||
                         InterpolatePolarTransform3x4(&before[start], &after[start], alpha, dstRows);
                    break;
                case PreScanSlotKind::ChangedPolarOnly:
                    ok = InterpolatePolarTransform3x4(&before[start], &after[start], alpha, dstRows);
                    break;
                case PreScanSlotKind::ChangedSlowFallback:
                    ok = blendBone3x4(&before[start], &after[start], dstRows);
                    break;
                default:
                    ok = false;
                    break;
                }
            } else {
                ok = blendBone3x4(&before[start], &after[start], dstRows);
            }

            if (ok) {
                pendingWrites[pendingCount++].Start = start;
                paletteSlots[paletteSlotCount++] = start;
                sawAnyValidBone = true;
                continue;
            }
            if (everSawUnchangedGap) {
                // Past an unchanged unused slot: drop only the incomplete
                // trailing segment after the gap so stale uniforms from an
                // unrelated earlier draw never invalidate prior valid bones.
                pendingCount = safePendingCount;
                paletteSlotCount = safePaletteSlotCount;
                stoppedEarlyOut = true;
                break;
            }
            paletteSlots[paletteSlotCount++] = start;
            paletteFailed = true;
            stoppedEarlyOut = true;
            break;
        }
    };
    const auto processPaletteAt = [&](size_t base) noexcept -> bool {
        // Compute the contiguous scan bound [base, scanEnd) in O(1) via the
        // first blocked row (already handled or strictly-direct), then tighten
        // for leadMoves if active.
        const uint64_t blocked0 = handled0 | directOnly0;
        const uint64_t blocked1 = handled1 | directOnly1;
        size_t firstBlocked = kRows;
        if (base < 64U) {
            const uint64_t b0 = blocked0 >> base;
            if (b0 != 0U) {
                firstBlocked = base + static_cast<size_t>(std::countr_zero(b0));
            } else if (blocked1 != 0U) {
                firstBlocked = 64U + static_cast<size_t>(std::countr_zero(blocked1));
            }
        } else {
            const uint64_t b1 = blocked1 >> (base - 64U);
            if (b1 != 0U) {
                firstBlocked = base + static_cast<size_t>(std::countr_zero(b1));
            }
        }
        if (firstBlocked > kRows) firstBlocked = kRows;
        size_t scanEnd = (firstBlocked >= base)
                             ? (base + ((firstBlocked - base) / 3U) * 3U)
                             : base;
        if (leadMoves != nullptr) [[unlikely]] {
            size_t leadEnd = base;
            for (; leadEnd + 3U <= scanEnd; leadEnd += 3U) {
                if (!((*leadMoves)[leadEnd] && (*leadMoves)[leadEnd + 1U] &&
                      (*leadMoves)[leadEnd + 2U])) {
                    break;
                }
            }
            scanEnd = leadEnd;
        }
        const uint32_t referencedSlotMask = SkeletonPaletteVertexSlots(previous, current, base);
        // Trim trailing unchanged zero-row slots (unused palette tail like
        // c73..c84), and when vertex bone indices are known, clamp scanEnd to
        // the highest referenced bone slot so trailing stale slots from earlier
        // draws never enter scanning or memoization.
        size_t trimmedEnd = scanEnd;
        if (referencedSlotMask != 0U) {
            const size_t highestSlotCount = static_cast<size_t>(32U - std::countl_zero(referencedSlotMask));
            const size_t refEnd = base + highestSlotCount * 3U;
            if (refEnd < trimmedEnd) {
                trimmedEnd = refEnd;
            }
        }
        while (trimmedEnd >= base + 3U) {
            const size_t slotStart = trimmedEnd - 3U;
            const size_t slotIdx = (slotStart - base) / 3U;
            if (referencedSlotMask != 0U &&
                (slotIdx >= 32U || (referencedSlotMask & (uint32_t{1U} << slotIdx)) == 0U)) {
                trimmedEnd = slotStart;
                continue;
            }
            if (Rows3Equal(&before[slotStart], &after[slotStart]) &&
                HasZeroRow3x3(&before[slotStart])) {
                trimmedEnd = slotStart;
            } else {
                break;
            }
        }
        if (trimmedEnd == base) {
            return false;
        }

        const bool usePaletteMemo = (leadMoves == nullptr) && (trimmedEnd - base >= 6U);
        PaletteMemoTable* memoTable = nullptr;
        uint64_t rootTag = 0U;
        bool admitToMemo = false;
        if (usePaletteMemo) {
            thread_local std::unique_ptr<PaletteMemoTable> paletteMemo;
            if (!paletteMemo) [[unlikely]] paletteMemo = std::make_unique<PaletteMemoTable>();
            memoTable = paletteMemo.get();
            rootTag = HashPaletteRootTag(base, alphaBits, referencedSlotMask, &before[base], &after[base]);

            const auto matchesEntry = [&](const PaletteMemoEntry& e) noexcept -> bool {
                if ((e.Flags & 1U) == 0U || e.Base != base || e.AlphaBits != alphaBits ||
                    e.ReferencedSlotMask != referencedSlotMask) return false;
                const bool stoppedEarly = (e.Flags & 8U) != 0U;
                if (e.TrimmedEnd != trimmedEnd &&
                    !(stoppedEarly && trimmedEnd >= base + static_cast<size_t>(e.InspectedRows))) {
                    return false;
                }
                const size_t rowsToCheck = e.InspectedRows;
                if (rowsToCheck == 0U || base + rowsToCheck > kRows) return false;
                if ((e.Flags & 16U) != 0U &&
                    (!Sm3dlPicaBytesEqualFixed16<48>(&before[0x5AU], e.CamBefore.data()) ||
                     !Sm3dlPicaBytesEqualFixed16<48>(&after[0x5AU], e.CamAfter.data()))) {
                    return false;
                }
                return RowsRangeEqual(&before[base], e.BeforeRows.data(), rowsToCheck) &&
                       RowsRangeEqual(&after[base], e.AfterRows.data(), rowsToCheck);
            };

            const auto replayEntry = [&](const PaletteMemoEntry& e) noexcept -> bool {
                const bool sawValid = (e.Flags & 2U) != 0U;
                const bool failed = (e.Flags & 4U) != 0U;
                if (!failed && sawValid) {
                    for (size_t i = 0; i < e.PendingCount; ++i) {
                        const size_t s = e.PendingStarts[i];
                        vertexUniforms.Floats[s] = e.PendingRows[i][0];
                        vertexUniforms.Floats[s + 1U] = e.PendingRows[i][1];
                        vertexUniforms.Floats[s + 2U] = e.PendingRows[i][2];
                    }
                    for (size_t i = 0; i < e.PaletteSlotCount; ++i) {
                        markHandled3(e.PaletteSlots[i]);
                    }
                    return true;
                }
                if (failed) {
                    for (size_t i = 0; i < e.PaletteSlotCount; ++i) {
                        markHandled3(e.PaletteSlots[i]);
                    }
                    return true;
                }
                return false;
            };

            // 1. Scan 16 root tags in L1 (2 cache lines, full 16-way associativity).
            for (size_t i = 0U; i < PaletteMemoTable::kEntries; ++i) {
                if (memoTable->EntryTags[i] == rootTag) {
                    const PaletteMemoEntry& e = memoTable->Entries[i];
                    if (matchesEntry(e)) {
                        memoTable->ClockRef[i] = 1U;
                        return replayEntry(e);
                    }
                }
            }

            // 2. Admission filter: only pay the ~3 KB memo copy once a root
            //    bone has appeared at least twice (shared character submeshes).
            for (size_t i = 0U; i < PaletteMemoTable::kSeenSize; ++i) {
                if (memoTable->SeenTags[i] == rootTag) {
                    admitToMemo = true;
                    break;
                }
            }
            if (!admitToMemo) {
                memoTable->SeenTags[memoTable->SeenNext] = rootTag;
                memoTable->SeenNext =
                    static_cast<uint8_t>((memoTable->SeenNext + 1U) & (PaletteMemoTable::kSeenSize - 1U));
            }
        }

        std::array<PreScanSlot, 32> preSlots;
        size_t preScannedCount = 0U;
        std::array<PendingBoneWrite, 32> pendingWrites;
        std::array<size_t, 32> paletteSlots;
        size_t pendingCount = 0U;
        size_t paletteSlotCount = 0U;
        bool sawAnyValidBone = false;
        bool paletteFailed = false;
        bool rootRelativeRejected = false;
        size_t inspectedEnd1 = base;
        bool stoppedEarly1 = false;
        bool usedCameraView = false;

        runPaletteScan(base, trimmedEnd, true, referencedSlotMask, preSlots, preScannedCount, pendingWrites, pendingCount, paletteSlots, paletteSlotCount,
                       sawAnyValidBone, paletteFailed, rootRelativeRejected,
                       inspectedEnd1, stoppedEarly1, usedCameraView);
        size_t inspectedEnd = inspectedEnd1;
        bool stoppedEarly = stoppedEarly1;
        if (rootRelativeRejected) {
            size_t inspectedEnd2 = base;
            bool stoppedEarly2 = false;
            runPaletteScan(base, trimmedEnd, false, referencedSlotMask, preSlots, preScannedCount, pendingWrites, pendingCount, paletteSlots, paletteSlotCount,
                           sawAnyValidBone, paletteFailed, rootRelativeRejected,
                           inspectedEnd2, stoppedEarly2, usedCameraView);
            inspectedEnd = std::max(inspectedEnd1, inspectedEnd2);
            stoppedEarly = stoppedEarly2;
        }

        if (admitToMemo && memoTable != nullptr &&
            inspectedEnd > base &&
            pendingCount <= PaletteMemoEntry::kMaxSlots &&
            paletteSlotCount <= PaletteMemoEntry::kMaxSlots) {
            uint8_t slotIdx = memoTable->NextInsert;
            while (memoTable->EntryTags[slotIdx] != 0U && memoTable->ClockRef[slotIdx] != 0U) {
                memoTable->ClockRef[slotIdx] = 0U;
                slotIdx = static_cast<uint8_t>((slotIdx + 1U) & (PaletteMemoTable::kEntries - 1U));
            }
            memoTable->NextInsert =
                static_cast<uint8_t>((slotIdx + 1U) & (PaletteMemoTable::kEntries - 1U));
            memoTable->EntryTags[slotIdx] = rootTag;
            memoTable->ClockRef[slotIdx] = 1U;
            PaletteMemoEntry& dst = memoTable->Entries[slotIdx];
            const size_t inspectedRows = inspectedEnd - base;
            dst.AlphaBits = alphaBits;
            dst.Base = static_cast<uint8_t>(base);
            dst.TrimmedEnd = static_cast<uint8_t>(trimmedEnd);
            dst.InspectedRows = static_cast<uint8_t>(inspectedRows);
            dst.PendingCount = static_cast<uint8_t>(pendingCount);
            dst.PaletteSlotCount = static_cast<uint8_t>(paletteSlotCount);
            dst.Flags = static_cast<uint8_t>(
                1U | (sawAnyValidBone ? 2U : 0U) | (paletteFailed ? 4U : 0U) |
                (stoppedEarly ? 8U : 0U) | (usedCameraView ? 16U : 0U));
            dst.ReferencedSlotMask = referencedSlotMask;
            std::memcpy(dst.BeforeRows.data(), &before[base], inspectedRows * 16U);
            std::memcpy(dst.AfterRows.data(), &after[base], inspectedRows * 16U);
            if (usedCameraView) {
                std::memcpy(dst.CamBefore.data(), &before[0x5AU], 48U);
                std::memcpy(dst.CamAfter.data(), &after[0x5AU], 48U);
            }
            for (size_t i = 0; i < pendingCount; ++i) {
                dst.PendingStarts[i] = static_cast<uint8_t>(pendingWrites[i].Start);
                dst.PendingRows[i] = pendingWrites[i].Rows;
            }
            for (size_t i = 0; i < paletteSlotCount; ++i) {
                dst.PaletteSlots[i] = static_cast<uint8_t>(paletteSlots[i]);
            }
        }

        if (!paletteFailed && sawAnyValidBone) {
            for (size_t i = 0; i < pendingCount; ++i) {
                const auto& w = pendingWrites[i];
                vertexUniforms.Floats[w.Start] = w.Rows[0];
                vertexUniforms.Floats[w.Start + 1U] = w.Rows[1];
                vertexUniforms.Floats[w.Start + 2U] = w.Rows[2];
            }
            for (size_t i = 0; i < paletteSlotCount; ++i) {
                markHandled3(paletteSlots[i]);
            }
            return true;
        }
        if (paletteFailed) {
            // Keep the linear row blend across the whole palette and mark the
            // already-seen slots handled so neither fallback pass nor another
            // base partially slerps them.
            for (size_t i = 0; i < paletteSlotCount; ++i) {
                markHandled3(paletteSlots[i]);
            }
            return true;
        }
        return false;
    };

    // 1. MOVA-indexed bone palettes: explicit 3-row bases first (e.g.
    //    c25[a0.x], c26[a0.x], c27[a0.x]) so consecutive 3-row bone slots stay
    //    strictly aligned even across unchanged bones or single-axis turns.
    //    Skip completely when changedRows proves no row in [minIndexed..0x55]
    //    differs (every indexed slot is unchanged, and Step 1 never touches
    //    directOnly rows).
    if (hasIndexed) {
        const size_t minIndexed =
            indexed0 != 0U ? static_cast<size_t>(std::countr_zero(indexed0))
                           : 64U + static_cast<size_t>(std::countr_zero(indexed1));
        const uint64_t idxRange0 = minIndexed < 64U ? (~0ULL << minIndexed) : 0ULL;
        const uint64_t idxRange1 =
            minIndexed < 64U
                ? kHighMask
                : (minIndexed < kRows ? (kHighMask & (~0ULL << (minIndexed - 64U))) : 0ULL);
        const bool anyChangedInIndexedRange =
            changedRows == nullptr ||
            (((*changedRows)[0] & idxRange0) | ((*changedRows)[1] & idxRange1)) != 0ULL;
        if (anyChangedInIndexedRange) {
        RowMask exactReads{};
        if (ResolveConstantIndexedUniformReads(previous, current, reads, exactReads)) {
            const uint64_t ex0 = exactReads[0] & ~directOnly0;
            const uint64_t ex1 = (exactReads[1] & kHighMask) & ~directOnly1;
            const auto blendExactSlots = [&](const std::array<size_t, 32>& slots, size_t slotCount) noexcept {
                if (slotCount == 0U) return false;
                std::array<PendingBoneWrite, 32> writes{};
                size_t writeCount = 0U;
                bool anyValid = false;
                bool failed = false;
                for (size_t i = 0; i < slotCount; ++i) {
                    const size_t s = slots[i];
                    if (leadMoves != nullptr &&
                        !((*leadMoves)[s] && (*leadMoves)[s + 1U] && (*leadMoves)[s + 2U])) {
                        continue;
                    }
                    if (Rows3Equal(&before[s], &after[s])) {
                        if (!HasZeroRow3x3(&before[s]) && IsValidTransform3x4(&before[s])) {
                            anyValid = true;
                        }
                        continue;
                    }
                    if (InterpolateRigidTransform3x4Cached(&before[s], &after[s], alpha, alphaBits,
                                                           writes[writeCount].Rows.data()) ||
                        InterpolatePolarTransform3x4(&before[s], &after[s], alpha, writes[writeCount].Rows)) {
                        writes[writeCount++].Start = s;
                        anyValid = true;
                    } else {
                        failed = true;
                        break;
                    }
                }
                if (!failed && anyValid) {
                    for (size_t i = 0; i < writeCount; ++i) {
                        const auto& w = writes[i];
                        vertexUniforms.Floats[w.Start] = w.Rows[0];
                        vertexUniforms.Floats[w.Start + 1U] = w.Rows[1];
                        vertexUniforms.Floats[w.Start + 2U] = w.Rows[2];
                    }
                }
                for (size_t i = 0; i < slotCount; ++i) {
                    markHandled3(slots[i]);
                }
                return true;
            };
            bool handledExact = false;
            for (size_t wordIdx = 0; wordIdx < 2U; ++wordIdx) {
                uint64_t bits = wordIdx == 0U ? indexed0 : indexed1;
                while (bits != 0U) {
                    const size_t base = wordIdx * 64U + static_cast<size_t>(std::countr_zero(bits));
                    bits &= bits - 1U;
                    if (base + 3U > kRows ||
                        !maskBit(indexed0, indexed1, base + 1U) ||
                        !maskBit(indexed0, indexed1, base + 2U)) {
                        continue;
                    }
                    std::array<size_t, 32> slots{};
                    size_t slotCount = 0U;
                    for (size_t s = base; s + 3U <= kRows && slotCount < slots.size(); s += 3U) {
                        if (isFree3(s) &&
                            maskBit(ex0, ex1, s) &&
                            maskBit(ex0, ex1, s + 1U) &&
                            maskBit(ex0, ex1, s + 2U)) {
                            slots[slotCount++] = s;
                        }
                    }
                    if (blendExactSlots(slots, slotCount)) {
                        handledExact = true;
                    }
                }
            }
            if (!handledExact) {
                const size_t minIndexed =
                    indexed0 != 0U ? static_cast<size_t>(std::countr_zero(indexed0))
                                   : 64U + static_cast<size_t>(std::countr_zero(indexed1));
                std::array<size_t, 32> slots{};
                size_t slotCount = 0U;
                for (size_t s = minIndexed; s + 3U <= kRows && slotCount < slots.size();) {
                    if (isFree3(s) &&
                        maskBit(ex0, ex1, s) &&
                        maskBit(ex0, ex1, s + 1U) &&
                        maskBit(ex0, ex1, s + 2U)) {
                        slots[slotCount++] = s;
                        s += 3U;
                    } else {
                        ++s;
                    }
                }
                (void)blendExactSlots(slots, slotCount);
            }
        } else {
        const size_t minIndexed =
            indexed0 != 0U ? static_cast<size_t>(std::countr_zero(indexed0))
                           : 64U + static_cast<size_t>(std::countr_zero(indexed1));
        bool handledExplicitBase = false;
        for (size_t wordIdx = 0; wordIdx < 2U; ++wordIdx) {
            uint64_t bits = wordIdx == 0U ? indexed0 : indexed1;
            while (bits != 0U) {
                const size_t base = wordIdx * 64U + static_cast<size_t>(std::countr_zero(bits));
                bits &= bits - 1U;
                if (base + 3U > kRows ||
                    !maskBit(indexed0, indexed1, base + 1U) ||
                    !maskBit(indexed0, indexed1, base + 2U)) {
                    continue;
                }
                if (processPaletteAt(base)) {
                    handledExplicitBase = true;
                }
            }
        }
        // Fallback when the shader indexes from an earlier base (e.g. c0[a0.x]
        // with a0.x >= 25): lock onto each contiguous run of valid 3-row
        // transforms at or above minIndexed.
        if (!handledExplicitBase) {
            for (size_t row = minIndexed; row + 3U <= kRows;) {
                if (isHandled(row)) {
                    ++row;
                    continue;
                }
                if (processPaletteAt(row)) {
                    row += 3U;
                    continue;
                }
                ++row;
            }
        }
        }
        }
    }

    // 2. Directly read 3-row transforms (e.g. a rigid model matrix).
    if (hasDirect) {
        const uint64_t chg0 = changedRows != nullptr ? (*changedRows)[0] : ~0ULL;
        const uint64_t chg1 = changedRows != nullptr ? ((*changedRows)[1] & kHighMask) : kHighMask;
        if (((chg0 & directOnly0) | (chg1 & directOnly1)) != 0U) {
            const auto anyBitInSpan = [](uint64_t w0, uint64_t w1, size_t start, size_t count) noexcept -> bool {
                const uint64_t mask = (uint64_t{1} << count) - 1U;
                if (start + count <= 64U) [[likely]] return (w0 & (mask << start)) != 0U;
                if (start >= 64U) return (w1 & (mask << (start - 64U))) != 0U;
                const uint64_t lo = mask << start;
                const uint64_t hi = mask >> (64U - start);
                return ((w0 & lo) | (w1 & hi)) != 0U;
            };
            for (size_t wordIdx = 0; wordIdx < 2U; ++wordIdx) {
                uint64_t bits = wordIdx == 0U ? directOnly0 : directOnly1;
                while (bits != 0U) {
                    const size_t row = wordIdx * 64U + static_cast<size_t>(std::countr_zero(bits));
                    bits &= bits - 1U;
                    if (row + 3U > kRows || isHandled(row) ||
                        !maskBit(directOnly0, directOnly1, row + 1U) ||
                        !maskBit(directOnly0, directOnly1, row + 2U)) {
                        continue;
                    }
                    // Skip unchanged 3-row direct groups whose rows neither changed
                    // themselves nor can block an overlapping changed group at row+1/row+2.
                    if (changedRows != nullptr && !anyBitInSpan(chg0, chg1, row, 5U)) {
                        continue;
                    }
                    (void)processDirectGroup(row);
                }
            }
        }
    }
    if (hasIndexed || hasDirect) return;

    // 3. Synthetic plans without ProgramWords: honour explicit AffineLayout
    //    groups if present, or scan when UsesAddressRegister is set.
    if (program->AffineLayout.ModelView.Valid()) {
        for (size_t slot = 0; slot < program->AffineLayout.ModelView.MatrixCount; ++slot) {
            const size_t start =
                static_cast<size_t>(program->AffineLayout.ModelView.FirstUniform) + 3U * slot;
            if (start + 3U > kRows) break;
            (void)processDirectGroup(start);
        }
    }
    if (program->AffineLayout.Palette.Valid()) {
        (void)processPaletteAt(static_cast<size_t>(program->AffineLayout.Palette.FirstUniform));
    } else if (program->UsesAddressRegister) {
        for (size_t row = 0; row + 3U <= kRows;) {
            if (isHandled(row)) {
                ++row;
                continue;
            }
            if (processPaletteAt(row)) {
                row += 3U;
                continue;
            }
            ++row;
        }
    }
}

} // namespace

void InterpolateFloatRowsFast(std::array<float, 4>* __restrict dst,
                              const std::array<float, 4>* __restrict before,
                              const std::array<float, 4>* __restrict after,
                              size_t count, float alpha) noexcept {
    // IEEE-754 invariant: if either input (or alpha) is NaN or +/-Inf, then
    // before + (after - before) * alpha is guaranteed NaN or +/-Inf (exp 0xFF).
    // Checking only the output avoids reloading inputs and halves bit checks.
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vAlpha = vdupq_n_f32(alpha);
    const uint32x4_t expMask = vdupq_n_u32(0x7F800000U);
    const uint32x4_t expAdd = vdupq_n_u32(0x00800000U);
    uint32x4_t anyNonFinite = vdupq_n_u32(0U);
    size_t i = 0;
    for (; i + 4U <= count; i += 4U) {
        const float32x4_t vb0 = vld1q_f32(before[i].data());
        const float32x4_t va0 = vld1q_f32(after[i].data());
        const float32x4_t vb1 = vld1q_f32(before[i + 1U].data());
        const float32x4_t va1 = vld1q_f32(after[i + 1U].data());
        const float32x4_t vb2 = vld1q_f32(before[i + 2U].data());
        const float32x4_t va2 = vld1q_f32(after[i + 2U].data());
        const float32x4_t vb3 = vld1q_f32(before[i + 3U].data());
        const float32x4_t va3 = vld1q_f32(after[i + 3U].data());
        const float32x4_t vr0 = vb0 + (va0 - vb0) * vAlpha;
        const float32x4_t vr1 = vb1 + (va1 - vb1) * vAlpha;
        const float32x4_t vr2 = vb2 + (va2 - vb2) * vAlpha;
        const float32x4_t vr3 = vb3 + (va3 - vb3) * vAlpha;
        vst1q_f32(dst[i].data(), vr0);
        vst1q_f32(dst[i + 1U].data(), vr1);
        vst1q_f32(dst[i + 2U].data(), vr2);
        vst1q_f32(dst[i + 3U].data(), vr3);
        const uint32x4_t nf0 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr0), expMask), expAdd);
        const uint32x4_t nf1 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr1), expMask), expAdd);
        const uint32x4_t nf2 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr2), expMask), expAdd);
        const uint32x4_t nf3 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr3), expMask), expAdd);
        anyNonFinite = vorrq_u32(anyNonFinite, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
    }
    for (; i < count; ++i) {
        const float32x4_t vb0 = vld1q_f32(before[i].data());
        const float32x4_t va0 = vld1q_f32(after[i].data());
        const float32x4_t vr0 = vb0 + (va0 - vb0) * vAlpha;
        vst1q_f32(dst[i].data(), vr0);
        anyNonFinite = vorrq_u32(
            anyNonFinite,
            vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr0), expMask), expAdd));
    }
    const bool hasNonFinite = vmaxvq_u32(vshrq_n_u32(anyNonFinite, 31)) != 0U;
#elif defined(__SSE2__) && !defined(__FMA__)
    const __m128 vAlpha = _mm_set1_ps(alpha);
    const __m128i expMask = _mm_set1_epi32(0x7F800000);
    const __m128i expAdd = _mm_set1_epi32(0x00800000);
    __m128i anyNonFinite = _mm_setzero_si128();
    size_t i = 0;
    for (; i + 4U <= count; i += 4U) {
        const __m128 vb0 = _mm_loadu_ps(before[i].data());
        const __m128 va0 = _mm_loadu_ps(after[i].data());
        const __m128 vb1 = _mm_loadu_ps(before[i + 1U].data());
        const __m128 va1 = _mm_loadu_ps(after[i + 1U].data());
        const __m128 vb2 = _mm_loadu_ps(before[i + 2U].data());
        const __m128 va2 = _mm_loadu_ps(after[i + 2U].data());
        const __m128 vb3 = _mm_loadu_ps(before[i + 3U].data());
        const __m128 va3 = _mm_loadu_ps(after[i + 3U].data());
        const __m128 vr0 = _mm_add_ps(vb0, _mm_mul_ps(_mm_sub_ps(va0, vb0), vAlpha));
        const __m128 vr1 = _mm_add_ps(vb1, _mm_mul_ps(_mm_sub_ps(va1, vb1), vAlpha));
        const __m128 vr2 = _mm_add_ps(vb2, _mm_mul_ps(_mm_sub_ps(va2, vb2), vAlpha));
        const __m128 vr3 = _mm_add_ps(vb3, _mm_mul_ps(_mm_sub_ps(va3, vb3), vAlpha));
        _mm_storeu_ps(dst[i].data(), vr0);
        _mm_storeu_ps(dst[i + 1U].data(), vr1);
        _mm_storeu_ps(dst[i + 2U].data(), vr2);
        _mm_storeu_ps(dst[i + 3U].data(), vr3);
        const __m128i nf0 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vr0), expMask), expAdd);
        const __m128i nf1 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vr1), expMask), expAdd);
        const __m128i nf2 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vr2), expMask), expAdd);
        const __m128i nf3 = _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vr3), expMask), expAdd);
        anyNonFinite = _mm_or_si128(anyNonFinite, _mm_or_si128(_mm_or_si128(nf0, nf1), _mm_or_si128(nf2, nf3)));
    }
    for (; i < count; ++i) {
        const __m128 vb0 = _mm_loadu_ps(before[i].data());
        const __m128 va0 = _mm_loadu_ps(after[i].data());
        const __m128 vr0 = _mm_add_ps(vb0, _mm_mul_ps(_mm_sub_ps(va0, vb0), vAlpha));
        _mm_storeu_ps(dst[i].data(), vr0);
        anyNonFinite = _mm_or_si128(
            anyNonFinite,
            _mm_add_epi32(_mm_and_si128(_mm_castps_si128(vr0), expMask), expAdd));
    }
    const bool hasNonFinite = _mm_movemask_ps(_mm_castsi128_ps(anyNonFinite)) != 0;
#else
    uint64_t anyNonFinite = 0ULL;
    for (size_t i = 0; i < count; ++i) {
        for (size_t c = 0; c < 4U; ++c) {
            const float prevVal = before[i][c];
            dst[i][c] = prevVal + (after[i][c] - prevVal) * alpha;
        }
        uint64_t rLo = 0, rHi = 0;
        std::memcpy(&rLo, dst[i].data(), 8U);
        std::memcpy(&rHi, dst[i].data() + 2U, 8U);
        anyNonFinite |= ((rLo & kFloatExpMask64) + kFloatExpAdd64) |
                        ((rHi & kFloatExpMask64) + kFloatExpAdd64);
    }
    const bool hasNonFinite = (anyNonFinite & kFloatSignBit64) != 0ULL;
#endif
    if (hasNonFinite) [[unlikely]] {
        for (size_t i = 0; i < count; ++i) {
            for (size_t c = 0; c < 4U; ++c) {
                dst[i][c] = InterpolateFinite(before[i][c], after[i][c], alpha);
            }
        }
    }
}

void CopyFloatRowsSparse(std::array<float, 4>* __restrict dst,
                         const std::array<float, 4>* __restrict src,
                         uint32_t srcMask, uint32_t dstDirtyMask) noexcept {
    uint32_t copyPages = srcMask & 0x00FFFFFFU;
    uint32_t clearPages = (dstDirtyMask & ~srcMask) & 0x00FFFFFFU;
#if defined(__aarch64__) && defined(__ARM_NEON)
    while (copyPages != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(copyPages)) << 2U;
        copyPages &= copyPages - 1U;
        vst1q_f32(dst[i].data(), vld1q_f32(src[i].data()));
        vst1q_f32(dst[i + 1U].data(), vld1q_f32(src[i + 1U].data()));
        vst1q_f32(dst[i + 2U].data(), vld1q_f32(src[i + 2U].data()));
        vst1q_f32(dst[i + 3U].data(), vld1q_f32(src[i + 3U].data()));
    }
    if (clearPages != 0U) {
        const float32x4_t vZero = vdupq_n_f32(0.0F);
        while (clearPages != 0U) {
            const size_t i = static_cast<size_t>(std::countr_zero(clearPages)) << 2U;
            clearPages &= clearPages - 1U;
            vst1q_f32(dst[i].data(), vZero);
            vst1q_f32(dst[i + 1U].data(), vZero);
            vst1q_f32(dst[i + 2U].data(), vZero);
            vst1q_f32(dst[i + 3U].data(), vZero);
        }
    }
#else
    while (copyPages != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(copyPages)) << 2U;
        copyPages &= copyPages - 1U;
        std::memcpy(dst[i].data(), src[i].data(), 4U * sizeof(dst[0]));
    }
    while (clearPages != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(clearPages)) << 2U;
        clearPages &= clearPages - 1U;
        std::memset(dst[i].data(), 0, 4U * sizeof(dst[0]));
    }
#endif
}

void CopyVertexUniformsSparse(Sm3dlPicaVertexUniformState& dst,
                              const Sm3dlPicaVertexUniformState& src,
                              uint32_t srcMask, uint32_t dstDirtyMask) noexcept {
    dst.BooleanMask = src.BooleanMask;
    dst.FlipViewport = src.FlipViewport;
    dst.CanonicalizeNormquat = src.CanonicalizeNormquat;
    dst.PaddingZero = src.PaddingZero;
    dst.Integers = src.Integers;
    CopyFloatRowsSparse(dst.Floats.data(), src.Floats.data(), srcMask, dstDirtyMask);
}

void InterpolateFloatRowsFastMasked(
    std::array<float, 4>* __restrict dst,
    const std::array<float, 4>* __restrict before,
    const std::array<float, 4>* __restrict after,
    bool nw4cView, float alpha, uint32_t activePages,
    uint32_t dstDirtyMask, uint32_t changedPages = 0x00FFFFFFU) noexcept {
    const uint32_t fullMask = nw4cView ? 0x007FFFFFU : 0x003FFFFFU;
    uint32_t activeFull = activePages & fullMask;
    uint32_t changedFull = activeFull & changedPages;
    uint32_t unchangedFull = activeFull & ~changedPages;
    uint32_t clearFull = (dstDirtyMask & ~activePages) & fullMask;
    const size_t limit = nw4cView ? size_t{0x5DU} : size_t{0x5CU};
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vAlpha = vdupq_n_f32(alpha);
    const uint32x4_t expMask = vdupq_n_u32(0x7F800000U);
    const uint32x4_t expAdd = vdupq_n_u32(0x00800000U);
    uint32x4_t anyNonFinite = vdupq_n_u32(0U);
    while (changedFull != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(changedFull)) << 2U;
        changedFull &= changedFull - 1U;
        const float32x4_t vb0 = vld1q_f32(before[i].data());
        const float32x4_t va0 = vld1q_f32(after[i].data());
        const float32x4_t vb1 = vld1q_f32(before[i + 1U].data());
        const float32x4_t va1 = vld1q_f32(after[i + 1U].data());
        const float32x4_t vb2 = vld1q_f32(before[i + 2U].data());
        const float32x4_t va2 = vld1q_f32(after[i + 2U].data());
        const float32x4_t vb3 = vld1q_f32(before[i + 3U].data());
        const float32x4_t va3 = vld1q_f32(after[i + 3U].data());
        const float32x4_t vr0 = vb0 + (va0 - vb0) * vAlpha;
        const float32x4_t vr1 = vb1 + (va1 - vb1) * vAlpha;
        const float32x4_t vr2 = vb2 + (va2 - vb2) * vAlpha;
        const float32x4_t vr3 = vb3 + (va3 - vb3) * vAlpha;
        vst1q_f32(dst[i].data(), vr0);
        vst1q_f32(dst[i + 1U].data(), vr1);
        vst1q_f32(dst[i + 2U].data(), vr2);
        vst1q_f32(dst[i + 3U].data(), vr3);
        const uint32x4_t nf0 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr0), expMask), expAdd);
        const uint32x4_t nf1 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr1), expMask), expAdd);
        const uint32x4_t nf2 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr2), expMask), expAdd);
        const uint32x4_t nf3 = vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr3), expMask), expAdd);
        anyNonFinite = vorrq_u32(anyNonFinite, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
    }
    while (unchangedFull != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(unchangedFull)) << 2U;
        unchangedFull &= unchangedFull - 1U;
        vst1q_f32(dst[i].data(), vld1q_f32(after[i].data()));
        vst1q_f32(dst[i + 1U].data(), vld1q_f32(after[i + 1U].data()));
        vst1q_f32(dst[i + 2U].data(), vld1q_f32(after[i + 2U].data()));
        vst1q_f32(dst[i + 3U].data(), vld1q_f32(after[i + 3U].data()));
    }
    if (clearFull != 0U) {
        const float32x4_t vZero = vdupq_n_f32(0.0F);
        while (clearFull != 0U) {
            const size_t i = static_cast<size_t>(std::countr_zero(clearFull)) << 2U;
            clearFull &= clearFull - 1U;
            vst1q_f32(dst[i].data(), vZero);
            vst1q_f32(dst[i + 1U].data(), vZero);
            vst1q_f32(dst[i + 2U].data(), vZero);
            vst1q_f32(dst[i + 3U].data(), vZero);
        }
    }
    if (nw4cView) {
        if ((activePages & (1U << 23U)) != 0U) {
            const float32x4_t vb = vld1q_f32(before[92U].data());
            const float32x4_t va = vld1q_f32(after[92U].data());
            const float32x4_t vr = vb + (va - vb) * vAlpha;
            vst1q_f32(dst[92U].data(), vr);
            anyNonFinite = vorrq_u32(
                anyNonFinite,
                vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr), expMask), expAdd));
            vst1q_f32(dst[93U].data(), vld1q_f32(after[93U].data()));
            vst1q_f32(dst[94U].data(), vld1q_f32(after[94U].data()));
            vst1q_f32(dst[95U].data(), vld1q_f32(after[95U].data()));
        } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
            const float32x4_t vZero = vdupq_n_f32(0.0F);
            vst1q_f32(dst[92U].data(), vZero);
            vst1q_f32(dst[93U].data(), vZero);
            vst1q_f32(dst[94U].data(), vZero);
            vst1q_f32(dst[95U].data(), vZero);
        }
    } else {
        if ((activePages & (1U << 22U)) != 0U) {
            for (const size_t r : {size_t{88U}, size_t{90U}, size_t{91U}}) {
                const float32x4_t vb = vld1q_f32(before[r].data());
                const float32x4_t va = vld1q_f32(after[r].data());
                const float32x4_t vr = vb + (va - vb) * vAlpha;
                vst1q_f32(dst[r].data(), vr);
                anyNonFinite = vorrq_u32(
                    anyNonFinite,
                    vaddq_u32(vandq_u32(vreinterpretq_u32_f32(vr), expMask), expAdd));
            }
            vst1q_f32(dst[89U].data(), vld1q_f32(after[89U].data()));
        } else if ((dstDirtyMask & (1U << 22U)) != 0U) {
            const float32x4_t vZero = vdupq_n_f32(0.0F);
            vst1q_f32(dst[88U].data(), vZero);
            vst1q_f32(dst[89U].data(), vZero);
            vst1q_f32(dst[90U].data(), vZero);
            vst1q_f32(dst[91U].data(), vZero);
        }
        if ((activePages & (1U << 23U)) != 0U) {
            vst1q_f32(dst[92U].data(), vld1q_f32(after[92U].data()));
            vst1q_f32(dst[93U].data(), vld1q_f32(after[93U].data()));
            vst1q_f32(dst[94U].data(), vld1q_f32(after[94U].data()));
            vst1q_f32(dst[95U].data(), vld1q_f32(after[95U].data()));
        } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
            const float32x4_t vZero = vdupq_n_f32(0.0F);
            vst1q_f32(dst[92U].data(), vZero);
            vst1q_f32(dst[93U].data(), vZero);
            vst1q_f32(dst[94U].data(), vZero);
            vst1q_f32(dst[95U].data(), vZero);
        }
    }
    const bool hasNonFinite = vmaxvq_u32(vshrq_n_u32(anyNonFinite, 31)) != 0U;
#else
    uint64_t anyNonFinite = 0ULL;
    const auto interpRow = [&](size_t r) {
        for (size_t c = 0; c < 4U; ++c) {
            const float prevVal = before[r][c];
            dst[r][c] = prevVal + (after[r][c] - prevVal) * alpha;
        }
        uint64_t rLo = 0, rHi = 0;
        std::memcpy(&rLo, dst[r].data(), 8U);
        std::memcpy(&rHi, dst[r].data() + 2U, 8U);
        anyNonFinite |= ((rLo & kFloatExpMask64) + kFloatExpAdd64) |
                        ((rHi & kFloatExpMask64) + kFloatExpAdd64);
    };
    while (changedFull != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(changedFull)) << 2U;
        changedFull &= changedFull - 1U;
        interpRow(i);
        interpRow(i + 1U);
        interpRow(i + 2U);
        interpRow(i + 3U);
    }
    while (unchangedFull != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(unchangedFull)) << 2U;
        unchangedFull &= unchangedFull - 1U;
        std::memcpy(dst[i].data(), after[i].data(), 4U * sizeof(dst[0]));
    }
    while (clearFull != 0U) {
        const size_t i = static_cast<size_t>(std::countr_zero(clearFull)) << 2U;
        clearFull &= clearFull - 1U;
        std::memset(dst[i].data(), 0, 4U * sizeof(dst[0]));
    }
    if (nw4cView) {
        if ((activePages & (1U << 23U)) != 0U) {
            interpRow(92U);
            std::memcpy(dst[93U].data(), after[93U].data(), 3U * sizeof(dst[0]));
        } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
            std::memset(dst[92U].data(), 0, 4U * sizeof(dst[0]));
        }
    } else {
        if ((activePages & (1U << 22U)) != 0U) {
            interpRow(88U);
            dst[89U] = after[89U];
            interpRow(90U);
            interpRow(91U);
        } else if ((dstDirtyMask & (1U << 22U)) != 0U) {
            std::memset(dst[88U].data(), 0, 4U * sizeof(dst[0]));
        }
        if ((activePages & (1U << 23U)) != 0U) {
            std::memcpy(dst[92U].data(), after[92U].data(), 4U * sizeof(dst[0]));
        } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
            std::memset(dst[92U].data(), 0, 4U * sizeof(dst[0]));
        }
    }
    const bool hasNonFinite = (anyNonFinite & kFloatSignBit64) != 0ULL;
#endif
    if (hasNonFinite) [[unlikely]] {
        uint32_t fixPages = activePages & 0x00FFFFFFU;
        while (fixPages != 0U) {
            const size_t base = static_cast<size_t>(std::countr_zero(fixPages)) << 2U;
            fixPages &= fixPages - 1U;
            for (size_t k = 0; k < 4U; ++k) {
                const size_t r = base + k;
                if (r >= limit || (!nw4cView && r == 0x59U)) continue;
                for (size_t c = 0; c < 4U; ++c) {
                    dst[r][c] = InterpolateFinite(before[r][c], after[r][c], alpha);
                }
            }
        }
    }
}

using VisualAffine = std::array<std::array<double, 4>, 3>;
VisualAffine MultiplyAffine(const VisualAffine& left, const VisualAffine& right);
std::optional<VisualAffine> InvertAffine(const VisualAffine& m);
VisualAffine ReadAffine(const VisualUniformFloats& floats, size_t first);
bool FiniteAffine(const VisualAffine& m);
bool NearAffine(const VisualAffine& left, const VisualAffine& right);
bool IsNw4cViewModelC3C5Draw(const Sm3dlPicaVulkanDrawPlan& draw);

void InterpolateVisualVertexUniforms(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaVertexUniformState& vertexUniforms,
    const VisualFactoredPalette* palette = nullptr,
    const Fast::Renderer3ds::PicaRigidMotionRows* sharedMotion = nullptr,
    bool cameraRowsOnly = false,
    const std::array<uint64_t, 2>* rowMask = nullptr,
    bool initializedFromCurrent = true,
    VisualSampleMotionCache* motionCache = nullptr,
    uint32_t* dstNonZeroPageMask = nullptr,
    uint32_t changedPages = 0x00FFFFFFU,
    const std::array<uint64_t, 2>* changedRows = nullptr) {
    if (rowMask != nullptr) {
        // The changed position rows of a 2D layer draw (FlatPositionRows):
        // blended, never extrapolated; every other row keeps the newer
        // step's value.
        alpha = std::clamp(alpha, 0.0F, 1.0F);
        const auto& before = previous.VertexShader.Uniforms.Floats;
        const auto& after = current.VertexShader.Uniforms.Floats;
        if (!initializedFromCurrent) {
            if (dstNonZeroPageMask != nullptr && vertexUniforms.Floats.size() == 96U) {
                const uint32_t curMask =
                    current.DeferredMetaValid.Value
                        ? current.VertexFloatUniformNonZeroPageMask
                        : 0x00FFFFFFU;
                CopyFloatRowsSparse(vertexUniforms.Floats.data(), after.data(),
                                    curMask, *dstNonZeroPageMask);
            } else {
                vertexUniforms.Floats = after;
            }
        }
        const size_t rowLimit = std::min<size_t>(vertexUniforms.Floats.size(), 96U);
        for (size_t word = 0U; word < 2U; ++word) {
            uint64_t bits = (*rowMask)[word];
            const size_t base = word * 64U;
            while (bits != 0U) {
                const size_t index = base + static_cast<size_t>(std::countr_zero(bits));
                bits &= bits - 1U;
                if (index >= rowLimit) {
                    break;
                }
                if (SameFloatRowBits(before[index], after[index])) continue;
                for (size_t component = 0; component < 4; ++component)
                    vertexUniforms.Floats[index][component] = alpha == 0.0F ? before[index][component]
                        : alpha == 1.0F ? after[index][component]
                        : InterpolateFinite(before[index][component], after[index][component], alpha);
            }
        }
        if (dstNonZeroPageMask != nullptr) {
            *dstNonZeroPageMask = ActiveVertexFloatPageMask(previous, current);
        }
        return;
    }
    const auto& before = previous.VertexShader.Uniforms.Floats;
    const auto& after = current.VertexShader.Uniforms.Floats;
    if (!VertexUniformBlendAllowed(current)) {
        if (!initializedFromCurrent) {
            if (dstNonZeroPageMask != nullptr) {
                const uint32_t curMask =
                    current.DeferredMetaValid.Value
                        ? current.VertexFloatUniformNonZeroPageMask
                        : 0x00FFFFFFU;
                CopyFloatRowsSparse(vertexUniforms.Floats.data(), after.data(),
                                    curMask, *dstNonZeroPageMask);
                *dstNonZeroPageMask = curMask;
            } else {
                vertexUniforms.Floats = after;
            }
        }
        return;
    }
    alpha = std::clamp(alpha, 0.0F, kMaxSampleAlpha);
    // Projection c86-c89 and view c90-c92 (the programs VertexUniformBlendAllowed
    // lets through on this title keep them there).
    constexpr size_t kCameraFirstRow = 0x56U;
    constexpr size_t kCameraLastRow = 0x5CU;
    const bool nw4cView = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    const size_t limit = std::min(
        vertexUniforms.Floats.size(),
        cameraRowsOnly ? (kCameraLastRow + 1U) : (nw4cView ? size_t{0x5DU} : size_t{0x5CU}));

    if (cameraRowsOnly && !initializedFromCurrent) {
        if (dstNonZeroPageMask != nullptr && vertexUniforms.Floats.size() == 96U) {
            const uint32_t curMask =
                current.DeferredMetaValid.Value
                    ? current.VertexFloatUniformNonZeroPageMask
                    : 0x00FFFFFFU;
            CopyFloatRowsSparse(vertexUniforms.Floats.data(), after.data(),
                                curMask, *dstNonZeroPageMask);
            *dstNonZeroPageMask = ActiveVertexFloatPageMask(previous, current);
        } else {
            vertexUniforms.Floats = after;
        }
        initializedFromCurrent = true;
    }

    if (cameraRowsOnly && !nw4cView) {
        if (current.VertexShader.TemporalProgram) {
            const Dp4CameraUniformRows dp4Rows = FindDp4CameraUniformRows(*current.VertexShader.TemporalProgram);
            const auto blendRowRange = [&](size_t first, size_t count) noexcept {
                const size_t end = std::min(first + count, vertexUniforms.Floats.size());
                for (size_t row = first; row < end; ++row) {
                    if (SameFloatRowBits(before[row], after[row])) {
                        continue;
                    }
                    if (alpha == 0.0F) {
                        vertexUniforms.Floats[row] = before[row];
                    } else if (alpha == 1.0F) {
                        vertexUniforms.Floats[row] = after[row];
                    } else {
                        for (size_t comp = 0U; comp < 4U; ++comp) {
                            vertexUniforms.Floats[row][comp] =
                                InterpolateFinite(before[row][comp], after[row][comp], alpha);
                        }
                    }
                }
            };
            if (dp4Rows.HasProjection) {
                blendRowRange(dp4Rows.ProjectionFirstRow, 4U);
            }
            if (dp4Rows.HasView) {
                blendRowRange(dp4Rows.ViewFirstRow, 3U);
            }
        }
        return;
    }

    if (!cameraRowsOnly) {
        if (alpha == 0.0F) {
            if (dstNonZeroPageMask != nullptr && !initializedFromCurrent &&
                vertexUniforms.Floats.size() == 96U) {
                const uint32_t activePages = ActiveVertexFloatPageMask(previous, current);
                const uint32_t prevMask =
                    previous.DeferredMetaValid.Value
                        ? previous.VertexFloatUniformNonZeroPageMask
                        : 0x00FFFFFFU;
                const uint32_t dstDirtyMask = *dstNonZeroPageMask;
                const uint32_t fullMask = nw4cView ? 0x007FFFFFU : 0x003FFFFFU;
                CopyFloatRowsSparse(vertexUniforms.Floats.data(), before.data(),
                                    prevMask & fullMask, dstDirtyMask & fullMask);
                if (nw4cView) {
                    if ((activePages & (1U << 23U)) != 0U) {
                        vertexUniforms.Floats[92U] = before[92U];
                        std::memcpy(vertexUniforms.Floats[93U].data(), after[93U].data(),
                                    3U * sizeof(after[0]));
                    } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
                        std::memset(vertexUniforms.Floats[92U].data(), 0,
                                    4U * sizeof(after[0]));
                    }
                } else {
                    if ((activePages & (1U << 22U)) != 0U) {
                        vertexUniforms.Floats[88U] = before[88U];
                        vertexUniforms.Floats[89U] = after[89U];
                        vertexUniforms.Floats[90U] = before[90U];
                        vertexUniforms.Floats[91U] = before[91U];
                    } else if ((dstDirtyMask & (1U << 22U)) != 0U) {
                        std::memset(vertexUniforms.Floats[88U].data(), 0,
                                    4U * sizeof(after[0]));
                    }
                    if ((activePages & (1U << 23U)) != 0U) {
                        std::memcpy(vertexUniforms.Floats[92U].data(), after[92U].data(),
                                    4U * sizeof(after[0]));
                    } else if ((dstDirtyMask & (1U << 23U)) != 0U) {
                        std::memset(vertexUniforms.Floats[92U].data(), 0,
                                    4U * sizeof(after[0]));
                    }
                }
                *dstNonZeroPageMask = activePages;
                return;
            }
            const size_t prefixRows = std::min<size_t>(limit, nw4cView ? size_t{0x5DU} : size_t{0x59U});
            if (prefixRows != 0U) {
                std::memcpy(vertexUniforms.Floats.data(), before.data(), prefixRows * sizeof(before[0]));
            }
            if (!nw4cView) {
                if (!initializedFromCurrent && 0x59U < vertexUniforms.Floats.size()) {
                    vertexUniforms.Floats[0x59U] = after[0x59U];
                }
                if (0x5AU < limit) {
                    const size_t tailRows = limit - 0x5AU;
                    std::memcpy(&vertexUniforms.Floats[0x5AU], &before[0x5AU], tailRows * sizeof(before[0]));
                }
            }
            if (!initializedFromCurrent && limit < vertexUniforms.Floats.size()) {
                std::memcpy(&vertexUniforms.Floats[limit], &after[limit],
                            (vertexUniforms.Floats.size() - limit) * sizeof(after[0]));
            }
            if (dstNonZeroPageMask != nullptr) {
                *dstNonZeroPageMask = ActiveVertexFloatPageMask(previous, current);
            }
            return;
        }
        if (alpha == 1.0F) {
            if (!initializedFromCurrent) {
                if (dstNonZeroPageMask != nullptr) {
                    const uint32_t curMask =
                        current.DeferredMetaValid.Value
                            ? current.VertexFloatUniformNonZeroPageMask
                            : 0x00FFFFFFU;
                    CopyFloatRowsSparse(vertexUniforms.Floats.data(), after.data(),
                                        curMask, *dstNonZeroPageMask);
                    *dstNonZeroPageMask = curMask;
                } else {
                    vertexUniforms.Floats = after;
                }
            }
            return;
        }
    }

    bool tailHandled = false;
    if (!cameraRowsOnly &&
        vertexUniforms.Floats.data() != before.data() &&
        vertexUniforms.Floats.data() != after.data()) {
        if (dstNonZeroPageMask != nullptr && !initializedFromCurrent &&
            vertexUniforms.Floats.size() == 96U) {
            const uint32_t activePages = ActiveVertexFloatPageMask(previous, current);
            InterpolateFloatRowsFastMasked(
                vertexUniforms.Floats.data(), before.data(), after.data(),
                nw4cView, alpha, activePages, *dstNonZeroPageMask, changedPages);
            *dstNonZeroPageMask = activePages;
            tailHandled = true;
        } else {
            const size_t prefixRows = nw4cView ? limit : std::min<size_t>(limit, 0x59U);
            InterpolateFloatRowsFast(vertexUniforms.Floats.data(), before.data(), after.data(), prefixRows, alpha);
            if (!nw4cView) {
                if (!initializedFromCurrent && 0x59U < vertexUniforms.Floats.size()) {
                    vertexUniforms.Floats[0x59U] = after[0x59U];
                }
                if (0x5AU < limit) {
                    InterpolateFloatRowsFast(&vertexUniforms.Floats[0x5AU], &before[0x5AU], &after[0x5AU],
                                             limit - 0x5AU, alpha);
                }
            }
            if (dstNonZeroPageMask != nullptr) {
                *dstNonZeroPageMask = 0x00FFFFFFU;
            }
        }
    } else {
        const bool endpoint = alpha == 0.0F || alpha == 1.0F;
        const size_t firstRow = cameraRowsOnly ? kCameraFirstRow : 0U;
        for (size_t index = firstRow; index < limit; ++index) {
            if (!nw4cView && index == 0x59U) {
                if (!initializedFromCurrent) {
                    vertexUniforms.Floats[0x59U] = after[0x59U];
                }
                continue;
            }
            uint64_t bLo = 0, bHi = 0, aLo = 0, aHi = 0;
            std::memcpy(&bLo, before[index].data(), 8U);
            std::memcpy(&aLo, after[index].data(), 8U);
            std::memcpy(&bHi, before[index].data() + 2U, 8U);
            std::memcpy(&aHi, after[index].data() + 2U, 8U);
            if (((bLo ^ aLo) | (bHi ^ aHi)) == 0U) {
                if (!endpoint && (((aLo | aHi) & kFloatSignBit64) != 0ULL)) {
                    const uint32_t w0 = static_cast<uint32_t>(aLo);
                    const uint32_t w1 = static_cast<uint32_t>(aLo >> 32U);
                    const uint32_t w2 = static_cast<uint32_t>(aHi);
                    const uint32_t w3 = static_cast<uint32_t>(aHi >> 32U);
                    if (w0 == 0x80000000U || w1 == 0x80000000U ||
                        w2 == 0x80000000U || w3 == 0x80000000U) {
                        for (size_t component = 0; component < 4U; ++component) {
                            vertexUniforms.Floats[index][component] =
                                InterpolateFinite(before[index][component], after[index][component], alpha);
                        }
                        continue;
                    }
                }
                if (!initializedFromCurrent) {
                    std::memcpy(vertexUniforms.Floats[index].data(), &aLo, 8U);
                    std::memcpy(vertexUniforms.Floats[index].data() + 2U, &aHi, 8U);
                }
                continue;
            }
            if (alpha == 0.0F) {
                std::memcpy(vertexUniforms.Floats[index].data(), &bLo, 8U);
                std::memcpy(vertexUniforms.Floats[index].data() + 2U, &bHi, 8U);
                continue;
            }
            if (alpha == 1.0F) {
                if (!initializedFromCurrent) {
                    std::memcpy(vertexUniforms.Floats[index].data(), &aLo, 8U);
                    std::memcpy(vertexUniforms.Floats[index].data() + 2U, &aHi, 8U);
                }
                continue;
            }
            const uint64_t nonFinite =
                (((bLo & kFloatExpMask64) + kFloatExpAdd64) |
                 ((bHi & kFloatExpMask64) + kFloatExpAdd64) |
                 ((aLo & kFloatExpMask64) + kFloatExpAdd64) |
                 ((aHi & kFloatExpMask64) + kFloatExpAdd64)) &
                kFloatSignBit64;
            if (nonFinite == 0ULL) [[likely]] {
                for (size_t component = 0; component < 4U; ++component) {
                    const float prevVal = before[index][component];
                    vertexUniforms.Floats[index][component] =
                        prevVal + (after[index][component] - prevVal) * alpha;
                }
            } else {
                for (size_t component = 0; component < 4U; ++component) {
                    vertexUniforms.Floats[index][component] =
                        InterpolateFinite(before[index][component], after[index][component], alpha);
                }
            }
        }
    }
    if (!tailHandled && !initializedFromCurrent && limit < vertexUniforms.Floats.size()) {
        std::memcpy(&vertexUniforms.Floats[limit], &after[limit],
                    (vertexUniforms.Floats.size() - limit) * sizeof(after[0]));
    }
    if (cameraRowsOnly) {
        // For NW4C stencil shadow volumes storing View*Model in c3-c5, freezing
        // c3-c5 at t=1.0 while blending c86-c92 to t=alpha shifts the shadow by
        // the camera delta. Left-multiply after[3..5] by V(0)*inv(V(1)) and
        // blend to V(1)*M(1) so the shadow stays locked to the alpha camera.
        if (nw4cView && StencilBlendEnabled() && StencilDraw(current) && alpha > 0.0F && alpha < 1.0F &&
            before.size() >= 0x5DU && after.size() >= 0x5DU &&
            IsNw4cViewModelC3C5Draw(current)) {
            const auto curView = ReadAffine(after, 0x5AU);
            const auto prevView = ReadAffine(before, 0x5AU);
            if (!NearAffine(prevView, curView)) {
                if (const auto curViewInv = InvertAffine(curView)) {
                    const auto viewDelta = MultiplyAffine(prevView, *curViewInv);
                    const auto own = ReadAffine(after, 3U);
                    const auto moved = MultiplyAffine(viewDelta, own);
                    if (FiniteAffine(moved)) {
                        for (size_t r = 0U; r < 3U; ++r) {
                            for (size_t cCol = 0U; cCol < 4U; ++cCol) {
                                vertexUniforms.Floats[3U + r][cCol] =
                                    InterpolateFinite(static_cast<float>(moved[r][cCol]),
                                                      after[3U + r][cCol], alpha);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    if (alpha > 1.0F) {
        if (dstNonZeroPageMask != nullptr) {
            *dstNonZeroPageMask = 0x00FFFFFFU;
        }
        // Lead (extrapolation): only rows known to be transforms move on: the
        // camera rows (c86-c92) and the program's model-view and bone
        // palette matrices. Everything else (texture matrices and scrolling,
        // which wrap around, colours kept in uniforms, indices) takes the
        // newer step's values; extrapolating them made the river of World
        // 1-1 jump for one picture whenever its scroll wrapped.
        std::array<bool, 96> moves{};
        for (size_t row = 0x56U; row <= 0x5CU; ++row) moves[row] = true;
        if (const auto& program = current.VertexShader.TemporalProgram) {
            for (const auto* group : {&program->AffineLayout.ModelView, &program->AffineLayout.Palette}) {
                if (!group->Valid()) continue;
                for (size_t row = group->FirstUniform; row < group->FirstUniform + 3U * group->MatrixCount; ++row)
                    moves[row] = true;
            }
        }
        for (size_t row = 0; row < vertexUniforms.Floats.size() && row < after.size(); ++row) {
            if (!moves[row]) vertexUniforms.Floats[row] = after[row];
        }
        ApplyRigidUniformMatrixGroups(previous, current, alpha, vertexUniforms, &moves);
        return;
    }
    if (!(alpha > 0.0F && alpha < 1.0F)) return;
    // Fast-out for static NW4C world chunks where only the camera rows (c86..c92)
    // changed: zero model, bone, or texture-scroll uniforms moved, so skip both
    // the texture-unwrap L1/taint probe and rigid matrix decomposition completely.
    if (nw4cView && changedRows != nullptr) {
        constexpr uint64_t kNonCameraHighMask = (uint64_t{1} << (0x56U - 64U)) - 1U;
        if (((*changedRows)[0] | ((*changedRows)[1] & kNonCameraHighMask)) == 0U &&
            !CmbAffineLayouts(previous, current)) {
            return;
        }
    }
    const auto& previousProgram = previous.VertexShader.TemporalProgram;
    const auto& currentProgram = current.VertexShader.TemporalProgram;
    if (previousProgram && currentProgram) {
        if (currentProgram->CmbTextureCoordinates[0] || currentProgram->CmbTextureCoordinates[1] ||
            currentProgram->CmbTextureCoordinates[2]) {
            const auto previousTranslations = DescribeSm3dlTextureTranslations(
                previousProgram->CmbTextureCoordinates, before, previous.VertexShader.Uniforms.BooleanMask,
                previous.State, previous.FragmentShader.Uniforms.FragmentControl[2]);
            const auto currentTranslations = DescribeSm3dlTextureTranslations(
                currentProgram->CmbTextureCoordinates, after, current.VertexShader.Uniforms.BooleanMask,
                current.State, current.FragmentShader.Uniforms.FragmentControl[2]);
            Fast::Renderer3ds::InterpolatePicaTextureTranslations(
                before, after, previousTranslations, currentTranslations, alpha, vertexUniforms.Floats);
        } else if (previousProgram->ProgramWords && previousProgram->SwizzleWords &&
                   currentProgram->ProgramWords && currentProgram->SwizzleWords &&
                   !currentProgram->ProgramWords->empty() && !currentProgram->SwizzleWords->empty()) {
            // B42: Generic non-CMB (e.g. NW4C / SM3DL) periodic texture-scroll
            // unwrap (default on; SM3DL_INTERP_TEX_UNWRAP=0 or Switch
            // config/interp_tex_unwrap containing 0 disables it). The settings
            // menu's "Waterfall fix" row and the comparison cycle's texunwrap
            // variant turn it from that configured state while the game runs.
            static const bool kGenericTexUnwrapConfigured = [] {
#if defined(__SWITCH__)
                if (std::FILE* f = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_tex_unwrap").c_str(), "rb")) {
                    const int ch = std::fgetc(f);
                    std::fclose(f);
                    return ch != '0';
                }
                return true;
#else
                const char* env = std::getenv("SM3DL_INTERP_TEX_UNWRAP");
                return env == nullptr || env[0] != '0';
#endif
            }();
            if (kGenericTexUnwrapConfigured !=
                Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kTexUnwrap)) {
            // Cached taint pass isolates float uniform rows that reach
            // ONLY texcoord outputs (zero non-texcoord leakage and no MOVA or
            // branch dependence), and only changed rows are probed at two
            // distinct vertices with +/-delta to prove a constant vertex-
            // independent UV translation derivative (unit or non-unit scale).
            const auto hasPeriodicTexture = [](const Sm3dlPicaDecodedDrawState& s) noexcept {
                bool periodic = false;
                for (const auto& tex : s.Textures) {
                    if (!tex.Enabled) continue;
                    if (tex.Type != 0U) return false;
                    if (tex.WrapS == 2U || tex.WrapS == 3U || tex.WrapT == 2U || tex.WrapT == 3U) {
                        periodic = true;
                    }
                }
                return periodic;
            };
            const bool sameProgram =
                previousProgram.get() == currentProgram.get() ||
                (previousProgram->MainOffset == currentProgram->MainOffset &&
                 Sm3dlPicaBytesEqualFixed16<48>(&previousProgram->OutputSemantics,
                                                &currentProgram->OutputSemantics) &&
                 *previousProgram->ProgramWords == *currentProgram->ProgramWords &&
                 *previousProgram->SwizzleWords == *currentProgram->SwizzleWords);
            const bool eligible =
                sameProgram &&
                previous.VertexShader.Uniforms.BooleanMask == current.VertexShader.Uniforms.BooleanMask &&
                Sm3dlPicaBytesEqualFixed16<64>(&previous.VertexShader.Uniforms.Integers,
                                               &current.VertexShader.Uniforms.Integers) &&
                !previous.State.ShaderInterface.GeometryShaderEnabled &&
                !current.State.ShaderInterface.GeometryShaderEnabled &&
                ((previous.FragmentShader.Uniforms.FragmentControl[2] |
                  current.FragmentShader.Uniforms.FragmentControl[2]) & (1U << 10U)) == 0U &&
                hasPeriodicTexture(previous.State) && hasPeriodicTexture(current.State);
            if (eligible) {
                constexpr std::array<uint8_t, 6> kTexSemantics{12U, 13U, 14U, 15U, 22U, 23U};
                const auto& outSem = currentProgram->OutputSemantics;
                // Cached pure-texcoord row mask & alias info per (program, swizzles, entry, booleans, ints, semantics).
                struct TexTaintEntry {
                    std::shared_ptr<const std::vector<uint32_t>> ProgramWords;
                    std::shared_ptr<const std::vector<uint32_t>> SwizzleWords;
                    uint32_t MainOffset = 0U;
                    uint32_t BooleanMask = 0U;
                    std::array<std::array<uint8_t, 4>, 4> Integers{};
                    std::array<std::array<uint8_t, 2>, 24> Semantics{};
                    std::array<uint64_t, 2> PureRows{};
                    std::array<uint64_t, 2> TexRows{};
                    std::array<std::array<uint64_t, 2>, 6> TexCoordRows{};
                    std::array<bool, 6> TexAliased{};
                    std::array<uint8_t, 6> TexOutRegs{};
                    uint8_t TexOutRegCount = 0U;
                    bool StaticTaint = false;
                    bool AnyTexMapped = false;
                };
                struct TexTaintL1Slot {
                    const std::vector<uint32_t>* ProgPtr = nullptr;
                    const std::vector<uint32_t>* SwizPtr = nullptr;
                    uint32_t Entry = 0U;
                    uint32_t Bools = 0U;
                    std::array<std::array<uint32_t, 4>, 4> RawInts{};
                    std::array<std::array<uint8_t, 2>, 24> Sem{};
                    std::array<uint64_t, 2> PureRows{};
                    std::array<uint64_t, 2> TexRows{};
                    std::array<std::array<uint64_t, 2>, 6> TexCoordRows{};
                    std::array<bool, 6> TexAliased{};
                    std::array<uint8_t, 6> TexOutRegs{};
                    uint8_t TexOutRegCount = 0U;
                    bool StaticTaint = false;
                    bool AnyTexMapped = false;
                };
                static thread_local std::vector<TexTaintEntry> taintMemo;
                static thread_local std::array<TexTaintL1Slot, 32> taintL1{};

                std::array<uint64_t, 2> pureRows{};
                std::array<uint64_t, 2> texRowsMask{};
                std::array<std::array<uint64_t, 2>, 6> texCoordRows{};
                std::array<bool, 6> texAliased{};
                std::array<uint8_t, 6> texOutRegs{};
                uint8_t texOutRegCount = 0U;
                bool staticTaint = false;
                bool anyTexMapped = false;
                const auto* progPtr = currentProgram->ProgramWords.get();
                const auto* swizPtr = currentProgram->SwizzleWords.get();
                const auto& rawInts = current.VertexShader.Uniforms.Integers;
                const size_t l1Idx =
                    ((reinterpret_cast<uintptr_t>(progPtr) >> 4U) ^
                     (static_cast<uintptr_t>(currentProgram->MainOffset) * 31U) ^
                     static_cast<uintptr_t>(current.VertexShader.Uniforms.BooleanMask)) & 31U;
                auto& l1Slot = taintL1[l1Idx];
                static_assert(sizeof(rawInts) == 64U && sizeof(outSem) == 48U);
                bool l1Matched = false;
                if (l1Slot.ProgPtr == progPtr && l1Slot.SwizPtr == swizPtr &&
                    l1Slot.Entry == currentProgram->MainOffset &&
                    l1Slot.Bools == current.VertexShader.Uniforms.BooleanMask) [[likely]] {
                    const bool noChangedPure =
                        !l1Slot.AnyTexMapped ||
                        (changedRows != nullptr &&
                         ((l1Slot.PureRows[0] & (*changedRows)[0]) |
                          (l1Slot.PureRows[1] & (*changedRows)[1])) == 0U);
                    const bool metaMatch =
                        (l1Slot.StaticTaint || !l1Slot.AnyTexMapped ||
                         Sm3dlPicaBytesEqualFixed16<64>(&l1Slot.RawInts, &rawInts)) &&
                        Sm3dlPicaBytesEqualFixed16<48>(&l1Slot.Sem, &outSem);
                    if (metaMatch) [[likely]] {
                        if (noChangedPure) [[likely]] {
                            pureRows = {0ULL, 0ULL};
                            anyTexMapped = false;
                        } else {
                            pureRows = l1Slot.PureRows;
                            texRowsMask = l1Slot.TexRows;
                            texCoordRows = l1Slot.TexCoordRows;
                            texAliased = l1Slot.TexAliased;
                            texOutRegs = l1Slot.TexOutRegs;
                            texOutRegCount = l1Slot.TexOutRegCount;
                            staticTaint = l1Slot.StaticTaint;
                            anyTexMapped = l1Slot.AnyTexMapped;
                        }
                        l1Matched = true;
                    }
                }
                if (!l1Matched) {
                    std::array<std::array<uint8_t, 4>, 4> ints{};
                    for (size_t i = 0; i < 4U; ++i) {
                        for (size_t c = 0; c < 4U; ++c) {
                            ints[i][c] = static_cast<uint8_t>(rawInts[i][c] & 0xFFU);
                        }
                    }
                    bool hit = false;
                    for (const auto& entry : taintMemo) {
                        if (entry.ProgramWords.get() == progPtr &&
                            entry.SwizzleWords.get() == swizPtr &&
                            entry.MainOffset == currentProgram->MainOffset &&
                            entry.BooleanMask == current.VertexShader.Uniforms.BooleanMask &&
                            entry.Integers == ints && entry.Semantics == outSem) {
                            pureRows = entry.PureRows;
                            texRowsMask = entry.TexRows;
                            texCoordRows = entry.TexCoordRows;
                            texAliased = entry.TexAliased;
                            texOutRegs = entry.TexOutRegs;
                            texOutRegCount = entry.TexOutRegCount;
                            staticTaint = entry.StaticTaint;
                            anyTexMapped = entry.AnyTexMapped;
                            hit = true;
                            break;
                        }
                    }
                    if (!hit) {
                        uint16_t seenTexRegMask = 0U;
                        for (size_t tc = 0; tc < 6U; ++tc) {
                            const auto [reg, comp] = outSem[kTexSemantics[tc]];
                            if (reg >= 16U || comp >= 4U) continue;
                            anyTexMapped = true;
                            if ((seenTexRegMask & (uint16_t{1U} << reg)) == 0U) {
                                seenTexRegMask |= static_cast<uint16_t>(uint16_t{1U} << reg);
                                texOutRegs[texOutRegCount++] = reg;
                            }
                            for (size_t s = 0; s < 24U; ++s) {
                                if (s == kTexSemantics[tc]) continue;
                                if (outSem[s][0] == reg && outSem[s][1] == comp) {
                                    texAliased[tc] = true;
                                    break;
                                }
                            }
                        }
                        if (anyTexMapped) {
                            std::array<bool, 16> bools{};
                            for (size_t i = 0; i < 16U; ++i) {
                                bools[i] = ((current.VertexShader.Uniforms.BooleanMask >> i) & 1U) != 0U;
                            }
                            PicaVertexProgramCpuTaint taint{};
                            PicaVertexProgramCpuInput cpuIn{};
                            cpuIn.Program = *currentProgram->ProgramWords;
                            cpuIn.Swizzles = *currentProgram->SwizzleWords;
                            const uint64_t progId = TemporalProgramCpuIdentity(*currentProgram);
                            cpuIn.ProgramIdentity = progId;
                            cpuIn.SwizzleIdentity = progId;
                            cpuIn.FloatUniforms = &after;
                            cpuIn.IntegerUniforms = &ints;
                            cpuIn.BooleanUniforms = &bools;
                            cpuIn.EntryPoint = currentProgram->MainOffset;
                            const PicaVertexProgramCpuTaint* resolvedTaint =
                                TryGetStaticPicaVertexProgramTaint(cpuIn);
                            if (resolvedTaint != nullptr) {
                                staticTaint = true;
                            } else {
                                std::array<std::array<float, 4>, 16> taintInput{};
                                for (size_t r = 0; r < 16U; ++r) {
                                    taintInput[r] = {0.25F + 0.03F * float(r), 0.5F - 0.02F * float(r),
                                                     0.75F + 0.01F * float(r), 1.0F};
                                }
                                cpuIn.Taint = &taint;
                                const auto res = EvaluatePicaVertexProgramOnCpu(cpuIn, taintInput);
                                if (res.Completed) {
                                    resolvedTaint = &taint;
                                }
                            }
                            if (resolvedTaint != nullptr) {
                                std::array<uint64_t, 2> texRows{};
                                std::array<uint64_t, 2> nonTexRows = resolvedTaint->Discrete;
                                for (size_t s = 0; s < 24U; ++s) {
                                    const auto [reg, comp] = outSem[s];
                                    if (reg >= 16U || comp >= 4U) continue;
                                    const bool isTex = (s == 12U || s == 13U || s == 14U ||
                                                        s == 15U || s == 22U || s == 23U);
                                    const auto& rows = resolvedTaint->Outputs[reg][comp];
                                    if (isTex) {
                                        texRows[0] |= rows[0];
                                        texRows[1] |= rows[1];
                                    } else {
                                        nonTexRows[0] |= rows[0];
                                        nonTexRows[1] |= rows[1];
                                    }
                                }
                                constexpr uint64_t kHighRowMask = (uint64_t{1} << (96U - 64U)) - 1U;
                                for (size_t tc = 0; tc < 6U; ++tc) {
                                    const auto [reg, comp] = outSem[kTexSemantics[tc]];
                                    if (reg >= 16U || comp >= 4U) continue;
                                    texCoordRows[tc][0] = resolvedTaint->Outputs[reg][comp][0];
                                    texCoordRows[tc][1] = resolvedTaint->Outputs[reg][comp][1] & kHighRowMask;
                                }
                                texRowsMask[0] = texRows[0];
                                texRowsMask[1] = texRows[1] & kHighRowMask;
                                pureRows[0] = texRows[0] & ~nonTexRows[0];
                                pureRows[1] = (texRows[1] & ~nonTexRows[1]) & kHighRowMask;
                            }
                        }
                        if (taintMemo.size() >= 64U) taintMemo.clear();
                        taintMemo.push_back({currentProgram->ProgramWords, currentProgram->SwizzleWords,
                                             currentProgram->MainOffset, current.VertexShader.Uniforms.BooleanMask,
                                             ints, outSem, pureRows, texRowsMask, texCoordRows, texAliased,
                                             texOutRegs, texOutRegCount, staticTaint, anyTexMapped});
                    }
                    l1Slot.ProgPtr = progPtr;
                    l1Slot.SwizPtr = swizPtr;
                    l1Slot.Entry = currentProgram->MainOffset;
                    l1Slot.Bools = current.VertexShader.Uniforms.BooleanMask;
                    l1Slot.RawInts = rawInts;
                    l1Slot.Sem = outSem;
                    l1Slot.PureRows = pureRows;
                    l1Slot.TexRows = texRowsMask;
                    l1Slot.TexCoordRows = texCoordRows;
                    l1Slot.TexAliased = texAliased;
                    l1Slot.TexOutRegs = texOutRegs;
                    l1Slot.TexOutRegCount = texOutRegCount;
                    l1Slot.StaticTaint = staticTaint;
                    l1Slot.AnyTexMapped = anyTexMapped;
                }

                const uint64_t activePure0 =
                    changedRows != nullptr ? (pureRows[0] & (*changedRows)[0]) : pureRows[0];
                const uint64_t activePure1 =
                    changedRows != nullptr ? (pureRows[1] & (*changedRows)[1]) : pureRows[1];
                if (anyTexMapped && (activePure0 | activePure1) != 0U) {
                    // Collect only changed components of pure-texcoord rows.
                    struct ChangedComp {
                        uint8_t Row;
                        uint8_t Comp;
                    };
                    std::array<ChangedComp, 32> changedComps{};
                    size_t changedCount = 0U;
                    const std::array<uint64_t, 2> activePure{activePure0, activePure1};
                    for (size_t w = 0; w < 2U && changedCount < changedComps.size(); ++w) {
                        uint64_t bits = activePure[w];
                        while (bits != 0U && changedCount < changedComps.size()) {
                            const size_t row = w * 64U + static_cast<size_t>(std::countr_zero(bits));
                            bits &= bits - 1U;
                            if (row >= before.size() || row >= after.size() || RowsEqual(before[row], after[row])) {
                                continue;
                            }
                            for (uint8_t c = 0; c < 4U && changedCount < changedComps.size(); ++c) {
                                const float aVal = before[row][c];
                                const float bVal = after[row][c];
                                if (aVal != bVal && std::isfinite(aVal) && std::isfinite(bVal)) {
                                    changedComps[changedCount++] = {static_cast<uint8_t>(row), c};
                                }
                            }
                        }
                    }

                    if (changedCount > 0U) {
                        std::array<bool, 16> bools{};
                        for (size_t i = 0; i < 16U; ++i) {
                            bools[i] = ((current.VertexShader.Uniforms.BooleanMask >> i) & 1U) != 0U;
                        }
                        std::array<std::array<uint8_t, 4>, 4> ints{};
                        for (size_t i = 0; i < 4U; ++i) {
                            for (size_t c = 0; c < 4U; ++c) {
                                ints[i][c] = static_cast<uint8_t>(rawInts[i][c] & 0xFFU);
                            }
                        }
                        // Build probe vertex vA honoring vertex attribute arity and
                        // constant Instance-rate default attribute bindings (vB is
                        // deferred until a probeMemo miss).
                        std::array<uint8_t, 16> attrArity{};
                        std::array<bool, 16> attrConstant{};
                        std::array<std::array<float, 4>, 16> attrConstantValues{};
                        if (current.VertexAttributes.empty()) {
                            attrArity.fill(3U);
                        } else {
                            attrArity.fill(0U);
                            std::array<const Sm3dlPicaVulkanVertexBinding*, 16> bindingBySlot{};
                            for (const auto& binding : current.VertexBindings) {
                                if (binding.Binding < 16U) {
                                    bindingBySlot[binding.Binding] = &binding;
                                }
                            }
                            for (const auto& attr : current.VertexAttributes) {
                                if (attr.Location >= 16U) continue;
                                const Sm3dlPicaVulkanVertexBinding* matchedBinding =
                                    attr.Binding < 16U ? bindingBySlot[attr.Binding] : nullptr;
                                if (matchedBinding != nullptr &&
                                    matchedBinding->InputRate == Sm3dlPicaVertexInputRate::PerInstance &&
                                    attr.Format == Sm3dlPicaVertexFormat::Float &&
                                    attr.ComponentCount == 4U) {
                                    const auto bytes = matchedBinding->ResolvedBytes();
                                    if (static_cast<size_t>(attr.ByteOffset) + 16U <= bytes.size()) {
                                        attrConstant[attr.Location] = true;
                                        std::memcpy(attrConstantValues[attr.Location].data(),
                                                    bytes.data() + attr.ByteOffset, 16U);
                                        continue;
                                    }
                                }
                                attrArity[attr.Location] =
                                    std::max(attrArity[attr.Location], attr.ComponentCount);
                            }
                        }
                        std::array<std::array<float, 4>, 16> vA{};
                        for (size_t r = 0; r < 16U; ++r) {
                            if (attrConstant[r]) {
                                vA[r] = attrConstantValues[r];
                                continue;
                            }
                            const uint8_t arity = attrArity[r];
                            vA[r] = {0.0F, 0.0F, 0.0F, 1.0F};
                            if (arity >= 1U) vA[r][0] = 0.23F + 0.031F * float(r);
                            if (arity >= 2U) vA[r][1] = 0.51F - 0.027F * float(r);
                            if (arity >= 3U) vA[r][2] = 0.77F + 0.019F * float(r);
                            if (arity >= 4U) vA[r][3] = 1.0F;
                        }

                        const uint64_t progId = TemporalProgramCpuIdentity(*currentProgram);
                        // BW17-2: When static taint proved straight-line execution with zero
                        // MOVA, non-texcoord outputs cannot depend on pureRows, so evaluating
                        // only the backward-sliced texcoord output register(s) via
                        // PicaVertexProgramOutputSession is bit-identical and skips ~90% of
                        // shader instructions (plus copies only sliceReadMask rows, ~32-64 B).
                        static thread_local std::array<std::array<float, 4>, 96> texScratchBefore{};
                        static thread_local std::array<std::array<float, 4>, 96> texScratchAfter{};
                        std::array<PicaVertexProgramOutputSession, 4> texSessions;
                        std::array<uint64_t, 2> sliceReadMask{};
                        bool useTexSlice = false;
                        bool afterScratchReady = false;
                        if (staticTaint && texOutRegCount > 0U && texOutRegCount <= texSessions.size()) {
                            PicaVertexProgramCpuInput sliceIn{};
                            sliceIn.Program = *currentProgram->ProgramWords;
                            sliceIn.Swizzles = *currentProgram->SwizzleWords;
                            sliceIn.ProgramIdentity = progId;
                            sliceIn.SwizzleIdentity = progId;
                            sliceIn.FloatUniforms = &texScratchBefore;
                            sliceIn.IntegerUniforms = &ints;
                            sliceIn.BooleanUniforms = &bools;
                            sliceIn.EntryPoint = currentProgram->MainOffset;
                            bool allOk = true;
                            for (size_t k = 0; k < texOutRegCount; ++k) {
                                if (!texSessions[k].Init(sliceIn, texOutRegs[k]) ||
                                    !texSessions[k].HasStraightLineSlice() ||
                                    texSessions[k].Slice()->HasMova) {
                                    allOk = false;
                                    break;
                                }
                                sliceReadMask[0] |= texSessions[k].Slice()->StaticUniformReads[0];
                                sliceReadMask[1] |= texSessions[k].Slice()->StaticUniformReads[1];
                            }
                            if (allOk) {
                                for (size_t w = 0; w < 2U; ++w) {
                                    uint64_t bits = sliceReadMask[w];
                                    while (bits != 0ULL) {
                                        const size_t r = w * 64U + static_cast<size_t>(std::countr_zero(bits));
                                        bits &= bits - 1ULL;
                                        if (r < 96U) texScratchBefore[r] = before[r];
                                    }
                                }
                                useTexSlice = true;
                            }
                        }
                        const auto ensureAfterScratch = [&]() noexcept {
                            if (!useTexSlice || afterScratchReady) return;
                            for (size_t w = 0; w < 2U; ++w) {
                                uint64_t bits = sliceReadMask[w];
                                while (bits != 0ULL) {
                                    const size_t r = w * 64U + static_cast<size_t>(std::countr_zero(bits));
                                    bits &= bits - 1ULL;
                                    if (r < 96U) texScratchAfter[r] = after[r];
                                }
                            }
                            afterScratchReady = true;
                        };
                        const auto evalSlice = [&](const std::array<std::array<float, 4>, 96>* floats,
                                                   const std::array<std::array<float, 4>, 16>& verts) {
                            PicaVertexProgramCpuResult res{};
                            res.Completed = true;
                            for (size_t k = 0; k < texOutRegCount; ++k) {
                                texSessions[k].SetFloatUniforms(floats);
                                if (!texSessions[k].Eval(verts, res.Outputs[texOutRegs[k]])) {
                                    res.Completed = false;
                                    break;
                                }
                            }
                            return res;
                        };
                        const auto evalAt = [&](const std::array<std::array<float, 4>, 96>& floats,
                                                const std::array<std::array<float, 4>, 16>& verts) {
                            PicaVertexProgramCpuInput cpuIn{};
                            cpuIn.Program = *currentProgram->ProgramWords;
                            cpuIn.Swizzles = *currentProgram->SwizzleWords;
                            cpuIn.ProgramIdentity = progId;
                            cpuIn.SwizzleIdentity = progId;
                            cpuIn.FloatUniforms = &floats;
                            cpuIn.IntegerUniforms = &ints;
                            cpuIn.BooleanUniforms = &bools;
                            cpuIn.EntryPoint = currentProgram->MainOffset;
                            return EvaluatePicaVertexProgramOnCpu(cpuIn, verts);
                        };
                        struct ProvenTranslation {
                            uint8_t Row = 0U;
                            uint8_t Comp = 0U;
                            std::array<float, 6> Slopes{};
                        };
                        const auto nonTexUnchanged = [&](const PicaVertexProgramCpuResult& p,
                                                         const PicaVertexProgramCpuResult& base) noexcept {
                            if (useTexSlice) return true;
                            for (size_t s = 0; s < 24U; ++s) {
                                if (s == 12U || s == 13U || s == 14U || s == 15U || s == 22U || s == 23U) {
                                    continue;
                                }
                                const auto [reg, comp] = outSem[s];
                                if (reg >= 16U || comp >= 4U) continue;
                                if (p.Outputs[reg][comp] != base.Outputs[reg][comp]) return false;
                            }
                            return true;
                        };
                        // BW6d / BW16-2: Verified slope memo with 64-bit KeyHash pre-filter across
                        // consecutive scrolling frames (cuts 4 + 8*k CPU shader evals down to 2).
                        struct TexProbeMemoEntry {
                            uint64_t KeyHash = 0U;
                            uint64_t ProgId = 0U;
                            uint32_t MainOffset = 0U;
                            uint32_t BooleanMask = 0U;
                            std::array<std::array<uint8_t, 4>, 4> Integers{};
                            std::array<std::array<uint8_t, 2>, 24> Semantics{};
                            std::array<uint8_t, 16> AttrArity{};
                            std::array<bool, 16> AttrConstant{};
                            std::array<std::array<float, 4>, 16> AttrConstantValues{};
                            std::array<uint64_t, 2> TexRows{};
                            std::array<uint32_t, 96> UnchangedTexBits{};
                            uint8_t UnchangedTexCount = 0U;
                            uint8_t ProvenCount = 0U;
                            bool Valid = false;
                            std::array<ProvenTranslation, 16> Proven{};
                        };
                        static thread_local std::array<TexProbeMemoEntry, 32> probeMemo{};
                        static thread_local std::array<uint64_t, 32> probeMemoHashes{};
                        static thread_local uint32_t probeMemoValidMask = 0U;
                        static thread_local uint32_t probeMemoCursor = 0U;

                        // Fingerprint unchanged components of only the texcoords
                        // reached by `activePure` so unrelated changing rows on
                        // another texcoord (e.g. environment-map View*Model on
                        // texcoord2) do not invalidate scrolling UV memo hits.
                        std::array<uint64_t, 2> memoTexRows{};
                        for (size_t tc = 0; tc < 6U; ++tc) {
                            if (((texCoordRows[tc][0] & activePure0) | (texCoordRows[tc][1] & activePure1)) != 0U) {
                                memoTexRows[0] |= texCoordRows[tc][0];
                                memoTexRows[1] |= texCoordRows[tc][1];
                            }
                        }
                        if ((memoTexRows[0] | memoTexRows[1]) == 0U) {
                            memoTexRows = texRowsMask;
                        }
                        std::array<uint32_t, 96> curUnchangedBits{};
                        uint8_t curUnchangedCount = 0U;
                        bool canMemoProbe = (changedCount <= 16U);
                        for (size_t w = 0; w < 2U && canMemoProbe; ++w) {
                            uint64_t bits = memoTexRows[w];
                            while (bits != 0U && canMemoProbe) {
                                const size_t row = w * 64U + static_cast<size_t>(std::countr_zero(bits));
                                bits &= bits - 1U;
                                if (row >= before.size() || row >= after.size()) continue;
                                for (uint8_t c = 0; c < 4U; ++c) {
                                    bool isChanged = false;
                                    for (size_t ci = 0; ci < changedCount; ++ci) {
                                        if (changedComps[ci].Row == row && changedComps[ci].Comp == c) {
                                            isChanged = true;
                                            break;
                                        }
                                    }
                                    if (isChanged) continue;
                                    const uint32_t bBits = std::bit_cast<uint32_t>(before[row][c]);
                                    const uint32_t aBits = std::bit_cast<uint32_t>(after[row][c]);
                                    if (bBits != aBits || curUnchangedCount >= curUnchangedBits.size()) {
                                        canMemoProbe = false;
                                        break;
                                    }
                                    curUnchangedBits[curUnchangedCount++] = bBits;
                                }
                            }
                        }

                        uint64_t probeKeyHash = 0U;
                        if (canMemoProbe) {
                            probeKeyHash = progId ^
                                (uint64_t{currentProgram->MainOffset} << 32U) ^
                                uint64_t{current.VertexShader.Uniforms.BooleanMask};
                            probeKeyHash = (probeKeyHash ^ memoTexRows[0]) * 1099511628211ULL;
                            probeKeyHash = (probeKeyHash ^ memoTexRows[1]) * 1099511628211ULL;
                            probeKeyHash =
                                (probeKeyHash ^
                                 ((uint64_t{curUnchangedCount} << 8U) | uint64_t{changedCount})) *
                                1099511628211ULL;
                            for (size_t ci = 0; ci < changedCount; ++ci) {
                                probeKeyHash =
                                    (probeKeyHash ^
                                     ((uint64_t{changedComps[ci].Row} << 8U) | changedComps[ci].Comp)) *
                                    1099511628211ULL;
                            }
                        }

                        std::array<ProvenTranslation, 16> proven{};
                        size_t provenCount = 0U;
                        bool probeMemoVerified = false;
                        const auto baseBA = useTexSlice ? evalSlice(&texScratchBefore, vA) : evalAt(before, vA);
                        if (canMemoProbe && baseBA.Completed && probeMemoValidMask != 0U) {
                            for (uint32_t validBits = probeMemoValidMask; validBits != 0U;
                                 validBits &= validBits - 1U) {
                                const size_t memoIdx = static_cast<size_t>(std::countr_zero(validBits));
                                if (probeMemoHashes[memoIdx] != probeKeyHash) {
                                    continue;
                                }
                                const auto& entry = probeMemo[memoIdx];
                                if (!entry.Valid ||
                                    entry.KeyHash != probeKeyHash ||
                                    entry.ProvenCount != changedCount ||
                                    entry.ProgId != progId ||
                                    entry.MainOffset != currentProgram->MainOffset ||
                                    entry.BooleanMask != current.VertexShader.Uniforms.BooleanMask ||
                                    entry.TexRows != memoTexRows ||
                                    entry.UnchangedTexCount != curUnchangedCount ||
                                    entry.Integers != ints ||
                                    entry.Semantics != outSem ||
                                    entry.AttrArity != attrArity ||
                                    entry.AttrConstant != attrConstant) {
                                    continue;
                                }
                                bool constMatch = true;
                                for (size_t r = 0; r < 16U; ++r) {
                                    if (attrConstant[r] &&
                                        std::memcmp(entry.AttrConstantValues[r].data(),
                                                    attrConstantValues[r].data(), 16U) != 0) {
                                        constMatch = false;
                                        break;
                                    }
                                }
                                if (!constMatch) continue;
                                if (curUnchangedCount > 0U &&
                                    std::memcmp(entry.UnchangedTexBits.data(), curUnchangedBits.data(),
                                                curUnchangedCount * sizeof(uint32_t)) != 0) {
                                    continue;
                                }
                                bool compsMatch = true;
                                for (size_t ci = 0; ci < changedCount; ++ci) {
                                    if (entry.Proven[ci].Row != changedComps[ci].Row ||
                                        entry.Proven[ci].Comp != changedComps[ci].Comp) {
                                        compsMatch = false;
                                        break;
                                    }
                                }
                                if (!compsMatch) continue;

                                // Verify cached linear slopes at the current (before, after) values
                                // with a single delta evaluation on vA (2 evals total vs 4 + 8*k).
                                PicaVertexProgramCpuResult testBA{};
                                if (useTexSlice) {
                                    for (size_t ci = 0; ci < changedCount; ++ci) {
                                        const uint8_t row = changedComps[ci].Row;
                                        const uint8_t comp = changedComps[ci].Comp;
                                        texScratchBefore[row][comp] = after[row][comp];
                                    }
                                    testBA = evalSlice(&texScratchBefore, vA);
                                    for (size_t ci = 0; ci < changedCount; ++ci) {
                                        const uint8_t row = changedComps[ci].Row;
                                        const uint8_t comp = changedComps[ci].Comp;
                                        texScratchBefore[row][comp] = before[row][comp];
                                    }
                                } else {
                                    auto verifyFloats = before;
                                    for (size_t ci = 0; ci < changedCount; ++ci) {
                                        const uint8_t row = changedComps[ci].Row;
                                        const uint8_t comp = changedComps[ci].Comp;
                                        verifyFloats[row][comp] = after[row][comp];
                                    }
                                    testBA = evalAt(verifyFloats, vA);
                                }
                                if (testBA.Completed && nonTexUnchanged(testBA, baseBA)) {
                                    bool slopesMatch = true;
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        const auto [reg, oComp] = outSem[kTexSemantics[tc]];
                                        if (reg >= 16U || oComp >= 4U) continue;
                                        double predicted = 0.0;
                                        for (size_t ci = 0; ci < changedCount; ++ci) {
                                            const auto& p = entry.Proven[ci];
                                            const double du =
                                                double(after[p.Row][p.Comp]) - double(before[p.Row][p.Comp]);
                                            predicted += double(p.Slopes[tc]) * du;
                                        }
                                        const double actual =
                                            double(testBA.Outputs[reg][oComp]) - double(baseBA.Outputs[reg][oComp]);
                                        if (!std::isfinite(actual) ||
                                            std::abs(actual - predicted) >
                                                1.0e-4 * std::max(1.0, std::abs(predicted))) {
                                            slopesMatch = false;
                                            break;
                                        }
                                    }
                                    if (slopesMatch) {
                                        provenCount = entry.ProvenCount;
                                        for (size_t ci = 0; ci < provenCount; ++ci) {
                                            proven[ci] = entry.Proven[ci];
                                        }
                                        probeMemoVerified = true;
                                        break;
                                    }
                                }
                            }
                        }

                        bool probeReady = probeMemoVerified;
                        if (!probeMemoVerified && baseBA.Completed) {
                            std::array<std::array<float, 4>, 16> vB{};
                            for (size_t r = 0; r < 16U; ++r) {
                                if (attrConstant[r]) {
                                    vB[r] = attrConstantValues[r];
                                    continue;
                                }
                                const uint8_t arity = attrArity[r];
                                vB[r] = {0.0F, 0.0F, 0.0F, 1.0F};
                                if (arity >= 1U) vB[r][0] = 1.37F - 0.043F * float(r);
                                if (arity >= 2U) vB[r][1] = -0.69F + 0.053F * float(r);
                                if (arity >= 3U) vB[r][2] = 0.19F + 0.061F * float(r);
                                if (arity >= 4U) vB[r][3] = 0.37F + 0.023F * float(r);
                            }
                            const auto baseBB = useTexSlice ? evalSlice(&texScratchBefore, vB) : evalAt(before, vB);
                            if (baseBB.Completed) {
                                if (!useTexSlice) {
                                    texScratchBefore = before;
                                }
                                bool fullScratchAfterReady = false;
                                bool afterBaseEvaluated = false;
                                bool afterBaseCompleted = false;
                                PicaVertexProgramCpuResult baseAA{};
                                PicaVertexProgramCpuResult baseAB{};
                                constexpr float kProbeDelta = 0.25F;
                                // Exact necessary spread bound for the 8-sample check:
                                // if maxS - minS <= 1e-4 * max(1, |meanS|), then since
                                // |meanS| <= max(|s_k|) <= max(|sub|) + (maxS - minS),
                                // any subset must satisfy (subMax - subMin) <= (1e-4 / (1 - 1e-4)) * max(1, |subMax|, |subMin|).
                                constexpr double kSubsetSpreadTol = 1.0002e-4;
                                bool afterBaseFailed = false;
                                for (size_t i = 0; i < changedCount && provenCount < proven.size(); ++i) {
                                    const uint8_t row = changedComps[i].Row;
                                    const uint8_t comp = changedComps[i].Comp;
                                    const float origB = before[row][comp];
                                    const float origA = after[row][comp];

                                    // Stage 1 (2 evals): +delta on before (vA, vB). Rejects
                                    // vertex-dependent UV scales/rotations and aliased/leaking
                                    // uniforms immediately before running the remaining 6 evals.
                                    texScratchBefore[row][comp] = origB + kProbeDelta;
                                    const auto bAp = useTexSlice ? evalSlice(&texScratchBefore, vA) : evalAt(texScratchBefore, vA);
                                    const auto bBp = useTexSlice ? evalSlice(&texScratchBefore, vB) : evalAt(texScratchBefore, vB);
                                    if (!bAp.Completed || !bBp.Completed ||
                                        !nonTexUnchanged(bAp, baseBA) || !nonTexUnchanged(bBp, baseBB)) {
                                        texScratchBefore[row][comp] = origB;
                                        continue;
                                    }
                                    std::array<double, 6> s0Arr{};
                                    std::array<double, 6> s2Arr{};
                                    bool stage1Ok = true;
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        const auto [reg, oComp] = outSem[kTexSemantics[tc]];
                                        if (reg >= 16U || oComp >= 4U) continue;
                                        const double s0 =
                                            (double(bAp.Outputs[reg][oComp]) - double(baseBA.Outputs[reg][oComp])) / kProbeDelta;
                                        const double s2 =
                                            (double(bBp.Outputs[reg][oComp]) - double(baseBB.Outputs[reg][oComp])) / kProbeDelta;
                                        if (!std::isfinite(s0) || !std::isfinite(s2)) {
                                            stage1Ok = false;
                                            break;
                                        }
                                        if ((s0 != 0.0 || s2 != 0.0) && texAliased[tc]) {
                                            stage1Ok = false;
                                            break;
                                        }
                                        const double absMax = std::max(std::abs(s0), std::abs(s2));
                                        if (std::abs(s0 - s2) > kSubsetSpreadTol * std::max(1.0, absMax)) {
                                            stage1Ok = false;
                                            break;
                                        }
                                        s0Arr[tc] = s0;
                                        s2Arr[tc] = s2;
                                    }
                                    if (!stage1Ok) {
                                        texScratchBefore[row][comp] = origB;
                                        continue;
                                    }

                                    // Stage 2 (2 evals): -delta on before (vA, vB).
                                    texScratchBefore[row][comp] = origB - kProbeDelta;
                                    const auto bAm = useTexSlice ? evalSlice(&texScratchBefore, vA) : evalAt(texScratchBefore, vA);
                                    const auto bBm = useTexSlice ? evalSlice(&texScratchBefore, vB) : evalAt(texScratchBefore, vB);
                                    texScratchBefore[row][comp] = origB;
                                    if (!bAm.Completed || !bBm.Completed ||
                                        !nonTexUnchanged(bAm, baseBA) || !nonTexUnchanged(bBm, baseBB)) {
                                        continue;
                                    }
                                    std::array<double, 6> s1Arr{};
                                    std::array<double, 6> s3Arr{};
                                    bool stage2Ok = true;
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        const auto [reg, oComp] = outSem[kTexSemantics[tc]];
                                        if (reg >= 16U || oComp >= 4U) continue;
                                        const double s1 =
                                            (double(baseBA.Outputs[reg][oComp]) - double(bAm.Outputs[reg][oComp])) / kProbeDelta;
                                        const double s3 =
                                            (double(baseBB.Outputs[reg][oComp]) - double(bBm.Outputs[reg][oComp])) / kProbeDelta;
                                        if (!std::isfinite(s1) || !std::isfinite(s3)) {
                                            stage2Ok = false;
                                            break;
                                        }
                                        const double subMin = std::min({s0Arr[tc], s1, s2Arr[tc], s3});
                                        const double subMax = std::max({s0Arr[tc], s1, s2Arr[tc], s3});
                                        if ((subMin != 0.0 || subMax != 0.0) && texAliased[tc]) {
                                            stage2Ok = false;
                                            break;
                                        }
                                        const double absMax = std::max(std::abs(subMin), std::abs(subMax));
                                        if ((subMax - subMin) > kSubsetSpreadTol * std::max(1.0, absMax)) {
                                            stage2Ok = false;
                                            break;
                                        }
                                        s1Arr[tc] = s1;
                                        s3Arr[tc] = s3;
                                    }
                                    if (!stage2Ok) {
                                        continue;
                                    }

                                    // Lazily evaluate after endpoints only once a component passes
                                    // the before-side derivative check.
                                    if (!afterBaseEvaluated) {
                                        afterBaseEvaluated = true;
                                        if (useTexSlice) {
                                            ensureAfterScratch();
                                            baseAA = evalSlice(&texScratchAfter, vA);
                                            baseAB = evalSlice(&texScratchAfter, vB);
                                        } else {
                                            if (!fullScratchAfterReady) {
                                                texScratchAfter = after;
                                                fullScratchAfterReady = true;
                                            }
                                            baseAA = evalAt(after, vA);
                                            baseAB = evalAt(after, vB);
                                        }
                                        afterBaseCompleted = baseAA.Completed && baseAB.Completed;
                                    }
                                    if (!afterBaseCompleted) {
                                        afterBaseFailed = true;
                                        provenCount = 0U;
                                        break;
                                    }

                                    // Stage 3 (4 evals): +/-delta on after (vA, vB).
                                    texScratchAfter[row][comp] = origA + kProbeDelta;
                                    const auto aAp = useTexSlice ? evalSlice(&texScratchAfter, vA) : evalAt(texScratchAfter, vA);
                                    const auto aBp = useTexSlice ? evalSlice(&texScratchAfter, vB) : evalAt(texScratchAfter, vB);
                                    texScratchAfter[row][comp] = origA - kProbeDelta;
                                    const auto aAm = useTexSlice ? evalSlice(&texScratchAfter, vA) : evalAt(texScratchAfter, vA);
                                    const auto aBm = useTexSlice ? evalSlice(&texScratchAfter, vB) : evalAt(texScratchAfter, vB);
                                    texScratchAfter[row][comp] = origA;

                                    if (!aAp.Completed || !aBp.Completed || !aAm.Completed || !aBm.Completed) {
                                        continue;
                                    }
                                    if (!nonTexUnchanged(aAp, baseAA) || !nonTexUnchanged(aBp, baseAB) ||
                                        !nonTexUnchanged(aAm, baseAA) || !nonTexUnchanged(aBm, baseAB)) {
                                        continue;
                                    }

                                    ProvenTranslation cand{row, comp, {}};
                                    bool valid = true;
                                    bool anyAffected = false;
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        const auto [reg, oComp] = outSem[kTexSemantics[tc]];
                                        if (reg >= 16U || oComp >= 4U) continue;
                                        const double s[8] = {
                                            s0Arr[tc],
                                            s1Arr[tc],
                                            s2Arr[tc],
                                            s3Arr[tc],
                                            (double(aAp.Outputs[reg][oComp]) - double(baseAA.Outputs[reg][oComp])) / kProbeDelta,
                                            (double(baseAA.Outputs[reg][oComp]) - double(aAm.Outputs[reg][oComp])) / kProbeDelta,
                                            (double(aBp.Outputs[reg][oComp]) - double(baseAB.Outputs[reg][oComp])) / kProbeDelta,
                                            (double(baseAB.Outputs[reg][oComp]) - double(aBm.Outputs[reg][oComp])) / kProbeDelta,
                                        };
                                        double minS = s[0], maxS = s[0], sumS = 0.0;
                                        for (double v : s) {
                                            if (!std::isfinite(v)) {
                                                valid = false;
                                                break;
                                            }
                                            minS = std::min(minS, v);
                                            maxS = std::max(maxS, v);
                                            sumS += v;
                                        }
                                        if (!valid) break;
                                        if (minS == 0.0 && maxS == 0.0) continue;
                                        if (texAliased[tc]) {
                                            valid = false;
                                            break;
                                        }
                                        const double meanS = sumS * 0.125;
                                        const double absMean = std::abs(meanS);
                                        if (!(absMean > 1.0e-5) ||
                                            (maxS - minS) > 1.0e-4 * std::max(1.0, absMean)) {
                                            valid = false;
                                            break;
                                        }
                                        cand.Slopes[tc] = static_cast<float>(meanS);
                                        anyAffected = true;
                                    }
                                    if (valid && anyAffected) {
                                        proven[provenCount++] = cand;
                                    }
                                }
                                if (!afterBaseFailed) {
                                    if (canMemoProbe && provenCount > 0U && provenCount == changedCount) {
                                        const size_t memoSlot = (probeMemoCursor++) & 31U;
                                        auto& dst = probeMemo[memoSlot];
                                        probeMemoHashes[memoSlot] = probeKeyHash;
                                        probeMemoValidMask |= (uint32_t{1U} << memoSlot);
                                        dst.KeyHash = probeKeyHash;
                                        dst.ProgId = progId;
                                        dst.MainOffset = currentProgram->MainOffset;
                                        dst.BooleanMask = current.VertexShader.Uniforms.BooleanMask;
                                        dst.Integers = ints;
                                        dst.Semantics = outSem;
                                        dst.AttrArity = attrArity;
                                        dst.AttrConstant = attrConstant;
                                        dst.AttrConstantValues = attrConstantValues;
                                        dst.TexRows = memoTexRows;
                                        dst.UnchangedTexBits = curUnchangedBits;
                                        dst.UnchangedTexCount = curUnchangedCount;
                                        dst.ProvenCount = static_cast<uint8_t>(provenCount);
                                        dst.Valid = true;
                                        for (size_t ci = 0; ci < provenCount; ++ci) {
                                            dst.Proven[ci] = proven[ci];
                                        }
                                    }
                                    probeReady = true;
                                }
                            }
                        }
                        if (probeReady) {

                            if (provenCount > 0U) {
                                // For each texcoord slot tc, pick the primary proven translation
                                // (largest |slope * delta|) and fold any secondary additive
                                // changed translations on the same tc into CoordinateBias.
                                std::array<int, 6> ownerOfTc{-1, -1, -1, -1, -1, -1};
                                std::array<double, 6> bestMag{};
                                for (size_t idx = 0; idx < provenCount; ++idx) {
                                    const auto& p = proven[idx];
                                    const double du = std::abs(double(after[p.Row][p.Comp]) - double(before[p.Row][p.Comp]));
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        if (p.Slopes[tc] == 0.0F) continue;
                                        const double mag = std::abs(double(p.Slopes[tc])) * du;
                                        if (ownerOfTc[tc] < 0 || mag > bestMag[tc]) {
                                            ownerOfTc[tc] = static_cast<int>(idx);
                                            bestMag[tc] = mag;
                                        }
                                    }
                                }
                                const auto wrapOf = [](uint8_t mode) {
                                    return mode == 2U ? Fast::Renderer3ds::PicaTextureWrap::Repeat
                                         : mode == 3U ? Fast::Renderer3ds::PicaTextureWrap::MirroredRepeat
                                                      : Fast::Renderer3ds::PicaTextureWrap::NonPeriodic;
                                };
                                for (size_t idx = 0; idx < provenCount; ++idx) {
                                    const auto& p = proven[idx];
                                    bool ownsAny = false;
                                    for (size_t tc = 0; tc < 6U; ++tc) {
                                        if (ownerOfTc[tc] == static_cast<int>(idx)) {
                                            ownsAny = true;
                                            break;
                                        }
                                    }
                                    if (!ownsAny) continue;
                                    Fast::Renderer3ds::PicaTextureTranslations beforeT{}, afterT{};
                                    bool populated = false;
                                    for (uint8_t unit = 0; unit < 3U; ++unit) {
                                        for (uint8_t axis = 0; axis < 2U; ++axis) {
                                            const auto fillEndpoint = [&](const Sm3dlPicaDecodedDrawState& st,
                                                                          const std::array<std::array<float, 4>, 96>& fl,
                                                                          Fast::Renderer3ds::PicaTextureTranslation& dst) {
                                                const auto& tex = st.Textures[unit];
                                                if (!tex.Enabled) return;
                                                const uint8_t coordSet =
                                                    (unit == 2U && st.Texture2UsesCoordinate1) ? 1U : unit;
                                                const size_t tc = size_t(coordSet) * 2U + axis;
                                                if (p.Slopes[tc] == 0.0F) return;
                                                const double sign = axis == 0U ? 1.0 : -1.0;
                                                double bias = 0.0;
                                                for (size_t other = 0; other < provenCount; ++other) {
                                                    if (other == idx || proven[other].Slopes[tc] == 0.0F) continue;
                                                    bias += sign * double(proven[other].Slopes[tc]) *
                                                            double(fl[proven[other].Row][proven[other].Comp]);
                                                }
                                                dst.UniformRow = p.Row;
                                                dst.UniformComponent = p.Comp;
                                                dst.CoordinateSet = coordSet;
                                                dst.InputRegister = 0U;
                                                dst.Wrap = wrapOf(axis == 0U ? tex.WrapS : tex.WrapT);
                                                dst.CoordinateScale = static_cast<float>(sign * double(p.Slopes[tc]));
                                                dst.CoordinateBias = bias;
                                                populated = true;
                                            };
                                            fillEndpoint(previous.State, before, beforeT[2U * unit + axis]);
                                            fillEndpoint(current.State, after, afterT[2U * unit + axis]);
                                        }
                                    }
                                    if (populated) {
                                        Fast::Renderer3ds::InterpolatePicaTextureTranslations(
                                            before, after, beforeT, afterT, alpha, vertexUniforms.Floats);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            }
        }
    }
    if (!CmbAffineLayouts(previous, current)) {
        constexpr uint64_t kRigidHighMask = (uint64_t{1} << (0x56U - 64U)) - 1U;
        if (changedRows == nullptr ||
            ((*changedRows)[0] | ((*changedRows)[1] & kRigidHighMask)) != 0U) {
            ApplyRigidUniformMatrixGroups(previous, current, alpha, vertexUniforms, nullptr, changedRows);
        }
        return;
    }
    const std::optional<uint32_t> selected =
        palette != nullptr && palette->Prepared
            ? (palette->HasSelected ? std::optional<uint32_t>(palette->Selected) : std::nullopt)
            : CmbPaletteSlots(previous, current);
    if (!selected) return;
    const auto& layout = current.VertexShader.TemporalProgram->AffineLayout;
    // Palette outputs feed model-view inputs: two coordinate spaces, hence
    // separate motions. Commit both groups together or keep scalar fallback.
    // ModelView (c4..c6) and Palette (c20..c49) are disjoint, and
    // InterpolatePicaFactoredUniformGroup leaves output untouched on failure.
    const size_t mvFirst = layout.ModelView.FirstUniform;
    if (mvFirst + 3U <= vertexUniforms.Floats.size()) {
        if (palette != nullptr &&
            (palette->ModelViewMotionIndex == -2 || palette->MotionIndex == -2)) {
            return;
        }
        std::array<std::array<float, 4>, 3> savedModelView;
        std::memcpy(savedModelView.data(), &vertexUniforms.Floats[mvFirst], sizeof(savedModelView));
        bool mvOk = false;
        if (palette != nullptr && motionCache != nullptr && palette->ModelViewMotionIndex >= 0) {
            const auto& mvPrepared = motionCache->Set->Motions[static_cast<size_t>(palette->ModelViewMotionIndex)];
            mvOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroupPrepared(
                before, after, layout.ModelView, 1U, alpha, vertexUniforms.Floats,
                mvPrepared.Inverse, motionCache->ScrewFor(palette->ModelViewMotionIndex));
        } else {
            mvOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroup(
                before, after, layout.ModelView, 1U, alpha, vertexUniforms.Floats);
        }
        if (mvOk) {
            bool palOk = false;
            if (palette != nullptr && motionCache != nullptr && palette->MotionIndex >= 0) {
                const auto& palPrepared = motionCache->Set->Motions[static_cast<size_t>(palette->MotionIndex)];
                palOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroupPrepared(
                    before, after, layout.Palette, *selected, alpha, vertexUniforms.Floats,
                    palPrepared.Inverse, motionCache->ScrewFor(palette->MotionIndex));
            } else {
                palOk = Fast::Renderer3ds::InterpolatePicaFactoredUniformGroup(
                    before, after, layout.Palette, *selected, alpha, vertexUniforms.Floats, sharedMotion);
            }
            if (!palOk) {
                std::memcpy(&vertexUniforms.Floats[mvFirst], savedModelView.data(), sizeof(savedModelView));
            }
        }
    }
}

void InterpolateVisualFragmentUniforms(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaFragmentUniformState& fragmentUniforms,
    bool initializedFromCurrent = false,
    VisualLightingSampleMemo* lightingMemo = nullptr) {
    alpha = std::clamp(alpha, 0.0F, 1.0F);
    const bool endpoint = alpha == 0.0F || alpha == 1.0F;
    const auto& prev = previous.FragmentShader.Uniforms;
    const auto& cur = current.FragmentShader.Uniforms;
    const auto interpolateRow = [&](std::array<float, 4>& dst,
                                    const std::array<float, 4>& beforeRow,
                                    const std::array<float, 4>& afterRow) noexcept {
        if (SameInterpolatedFloatBlock(beforeRow, afterRow, endpoint)) {
            if (!initializedFromCurrent) {
                dst = afterRow;
            }
            return;
        }
        for (size_t component = 0; component < 4U; ++component) {
            dst[component] = InterpolateFinite(beforeRow[component], afterRow[component], alpha);
        }
    };
    if (SameInterpolatedFloatBlock(prev.TevConstants, cur.TevConstants, endpoint)) {
        if (!initializedFromCurrent) {
            fragmentUniforms.TevConstants = cur.TevConstants;
        }
    } else {
        for (size_t slot = 0; slot < fragmentUniforms.TevConstants.size(); ++slot) {
            interpolateRow(fragmentUniforms.TevConstants[slot], prev.TevConstants[slot], cur.TevConstants[slot]);
        }
    }
    interpolateRow(fragmentUniforms.CombinerBufferColor,
                   prev.CombinerBufferColor, cur.CombinerBufferColor);
    interpolateRow(fragmentUniforms.FogColor,
                   prev.FogColor, cur.FogColor);
    if ((prev.FogLut.SameStorage(cur.FogLut) &&
         (endpoint || prev.FogLut.IsCleanFinite())) ||
        SameInterpolatedFloatBlock(prev.FogLut.Values(), cur.FogLut.Values(),
                                   endpoint)) {
        if (!initializedFromCurrent &&
            !fragmentUniforms.FogLut.SameStorage(cur.FogLut)) {
            fragmentUniforms.FogLut = cur.FogLut;
        }
    } else {
        Sm3dlPicaFragmentUniformState::FogLutArray interpolatedFog{};
        const auto& prevFog = prev.FogLut.Values();
        const auto& curFog = cur.FogLut.Values();
        for (size_t entry = 0; entry < interpolatedFog.size(); ++entry) {
            for (size_t component = 0; component < 2U; ++component) {
                interpolatedFog[entry][component] =
                    InterpolateFinite(prevFog[entry][component],
                                      curFog[entry][component], alpha);
            }
        }
        fragmentUniforms.FogLut = interpolatedFog;
    }
    if (SameInterpolatedFloatBlock(prev.TextureLodBias, cur.TextureLodBias, endpoint)) {
        if (!initializedFromCurrent) {
            fragmentUniforms.TextureLodBias = cur.TextureLodBias;
        }
    } else {
        for (size_t component = 0;
             component < fragmentUniforms.TextureLodBias.size(); ++component) {
            fragmentUniforms.TextureLodBias[component] = InterpolateFinite(
                prev.TextureLodBias[component],
                cur.TextureLodBias[component], alpha);
        }
    }
    if (cur.LightingRevision == kSm3dlPicaLightingDisabledRevision) {
        fragmentUniforms.LightingRevision = kSm3dlPicaLightingDisabledRevision;
    } else if ((prev.LightingRevision & cur.LightingRevision &
                kSm3dlPicaLightingRevisionCleanBit) != 0U &&
               prev.LightingRevision == cur.LightingRevision) {
        if (!initializedFromCurrent &&
            (cur.LightingRevision == 0U ||
             fragmentUniforms.LightingRevision != cur.LightingRevision)) {
            fragmentUniforms.Lighting = cur.Lighting;
        }
        fragmentUniforms.LightingRevision = cur.LightingRevision;
    } else {
        const bool canMemo =
            lightingMemo != nullptr &&
            IsMemoizableLightingRevision(prev.LightingRevision) &&
            IsMemoizableLightingRevision(cur.LightingRevision);
        bool memoHit = false;
        if (canMemo) {
            for (uint8_t i = 0U; i < lightingMemo->Count; ++i) {
                const auto& e = lightingMemo->Entries[i];
                if (e.PrevRev == prev.LightingRevision &&
                    e.CurRev == cur.LightingRevision) {
                    if (e.SameAsCurrent) {
                        if (!initializedFromCurrent &&
                            fragmentUniforms.LightingRevision != cur.LightingRevision) {
                            fragmentUniforms.Lighting = cur.Lighting;
                        }
                        fragmentUniforms.LightingRevision = cur.LightingRevision;
                    } else {
                        if (fragmentUniforms.LightingRevision != e.SyntheticRev) {
                            fragmentUniforms.Lighting = e.Lighting;
                            fragmentUniforms.LightingRevision = e.SyntheticRev;
                        }
                    }
                    memoHit = true;
                    break;
                }
            }
        }
        if (!memoHit) {
            if (SameInterpolatedFloatBlock(prev.Lighting, cur.Lighting, endpoint)) {
                if (!initializedFromCurrent &&
                    (cur.LightingRevision == 0U ||
                     fragmentUniforms.LightingRevision != cur.LightingRevision)) {
                    fragmentUniforms.Lighting = cur.Lighting;
                }
                fragmentUniforms.LightingRevision = cur.LightingRevision;
                if (canMemo) {
                    const uint8_t slot =
                        lightingMemo->Count < lightingMemo->Entries.size()
                            ? lightingMemo->Count++
                            : static_cast<uint8_t>(lightingMemo->NextEvict++ & 7U);
                    auto& e = lightingMemo->Entries[slot];
                    e.PrevRev = prev.LightingRevision;
                    e.CurRev = cur.LightingRevision;
                    e.SyntheticRev = cur.LightingRevision;
                    e.SameAsCurrent = true;
                }
            } else {
                const auto interpolateVectors = [&](auto& output,
                                                    const auto& previousValues,
                                                    const auto& currentValues) {
                    for (size_t vector = 0; vector < output.size(); ++vector) {
                        interpolateRow(output[vector], previousValues[vector], currentValues[vector]);
                    }
                };
                interpolateVectors(fragmentUniforms.Lighting.Specular0,
                                   prev.Lighting.Specular0,
                                   cur.Lighting.Specular0);
                interpolateVectors(fragmentUniforms.Lighting.Specular1,
                                   prev.Lighting.Specular1,
                                   cur.Lighting.Specular1);
                interpolateVectors(fragmentUniforms.Lighting.Diffuse,
                                   prev.Lighting.Diffuse,
                                   cur.Lighting.Diffuse);
                interpolateVectors(fragmentUniforms.Lighting.Ambient,
                                   prev.Lighting.Ambient,
                                   cur.Lighting.Ambient);
                interpolateVectors(fragmentUniforms.Lighting.Position,
                                   prev.Lighting.Position,
                                   cur.Lighting.Position);
                interpolateVectors(
                    fragmentUniforms.Lighting.SpotDirection,
                    prev.Lighting.SpotDirection,
                    cur.Lighting.SpotDirection);
                interpolateVectors(fragmentUniforms.Lighting.Attenuation,
                                   prev.Lighting.Attenuation,
                                   cur.Lighting.Attenuation);
                interpolateRow(fragmentUniforms.Lighting.GlobalAmbient,
                               prev.Lighting.GlobalAmbient,
                               cur.Lighting.GlobalAmbient);
                if (canMemo) {
                    const uint64_t syntheticRev =
                        NextSyntheticInterpolatedLightingRevision();
                    fragmentUniforms.LightingRevision = syntheticRev;
                    const uint8_t slot =
                        lightingMemo->Count < lightingMemo->Entries.size()
                            ? lightingMemo->Count++
                            : static_cast<uint8_t>(lightingMemo->NextEvict++ & 7U);
                    auto& e = lightingMemo->Entries[slot];
                    e.PrevRev = prev.LightingRevision;
                    e.CurRev = cur.LightingRevision;
                    e.SyntheticRev = syntheticRev;
                    e.SameAsCurrent = false;
                    e.Lighting = fragmentUniforms.Lighting;
                } else {
                    fragmentUniforms.LightingRevision = 0U;
                }
            }
        }
    }
    fragmentUniforms.ShadowBiasConstant = InterpolateFinite(
        prev.ShadowBiasConstant,
        cur.ShadowBiasConstant, alpha);
    fragmentUniforms.ShadowBiasLinear = InterpolateFinite(
        prev.ShadowBiasLinear,
        cur.ShadowBiasLinear, alpha);
}

void InterpolateVisualViewport(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaViewportState& viewport) {
    alpha = std::clamp(alpha, 0.0F, 1.0F);
    viewport.HalfWidth = InterpolateFinite(previous.State.Viewport.HalfWidth, current.State.Viewport.HalfWidth, alpha);
    viewport.HalfHeight =
        InterpolateFinite(previous.State.Viewport.HalfHeight, current.State.Viewport.HalfHeight, alpha);
    viewport.DepthRange =
        InterpolateFinite(previous.State.Viewport.DepthRange, current.State.Viewport.DepthRange, alpha);
    viewport.NearPlane = InterpolateFinite(previous.State.Viewport.NearPlane, current.State.Viewport.NearPlane, alpha);
    if (ViewportPlacementGlides(previous.State.Viewport, current.State.Viewport)) {
        // The corner is whole pixels of the guest's target: the in-between
        // frame lands on the nearest one.
        const auto blendCorner = [alpha](int16_t before, int16_t after) {
            const float blended = InterpolateFinite(static_cast<float>(before), static_cast<float>(after), alpha);
            return static_cast<int16_t>(std::lround(blended));
        };
        viewport.CornerX = blendCorner(previous.State.Viewport.CornerX, current.State.Viewport.CornerX);
        viewport.CornerY = blendCorner(previous.State.Viewport.CornerY, current.State.Viewport.CornerY);
        viewport.WideCanvasShift = InterpolateFinite(previous.State.Viewport.WideCanvasShift,
                                                     current.State.Viewport.WideCanvasShift, alpha);
    }
}

void InterpolateVisualBlendConstantColor(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    std::array<float, 4>& blendConstantColor) {
    alpha = std::clamp(alpha, 0.0F, 1.0F);
    for (size_t component = 0; component < 4U; ++component) {
        blendConstantColor[component] = InterpolateFinite(
            previous.State.OutputMerger.Blend.ConstantColor[component],
            current.State.OutputMerger.Blend.ConstantColor[component], alpha);
    }
}

void InterpolateCompatibleVisualRenderState(
    const Sm3dlPicaVulkanDrawPlan& previous,
    const Sm3dlPicaVulkanDrawPlan& current, float alpha,
    Sm3dlPicaVertexUniformState& vertexUniforms,
    Sm3dlPicaFragmentUniformState& fragmentUniforms,
    Sm3dlPicaViewportState& viewport,
    std::array<float, 4>& blendConstantColor,
    const VisualFactoredPalette* palette = nullptr,
    const Fast::Renderer3ds::PicaRigidMotionRows* sharedMotion = nullptr,
    int weakPairPolicy = 0,
    bool initializedFromCurrent = false,
    VisualSampleMotionCache* motionCache = nullptr) {
    // weakPairPolicy (WeakPairPolicy() for a pair made by order): 1 blends
    // the camera rows only, 2 no vertex uniform row.
    if (weakPairPolicy != 2) {
        InterpolateVisualVertexUniforms(previous, current, alpha,
                                        vertexUniforms, palette, sharedMotion,
                                        weakPairPolicy == 1,
                                        nullptr, initializedFromCurrent, motionCache);
    }
    InterpolateVisualFragmentUniforms(previous, current, alpha,
                                      fragmentUniforms, initializedFromCurrent);
    InterpolateVisualViewport(previous, current, alpha, viewport);
    InterpolateVisualBlendConstantColor(previous, current, alpha,
                                        blendConstantColor);
}

void InterpolateCompatibleVisualDraw(const Sm3dlPicaVulkanDrawPlan& previous, const Sm3dlPicaVulkanDrawPlan& current,
                                     float alpha, Sm3dlPicaVulkanDrawPlan& output,
                                     VisualSceneLightInterpolation& scenePoints,
                                     const VisualFactoredPalette* palette = nullptr,
                                     const Fast::Renderer3ds::PicaRigidMotionRows* sharedMotion = nullptr,
                                     int weakPairPolicy = 0,
                                     VisualSampleMotionCache* motionCache = nullptr,
                                     bool strictUnique = false,
                                     bool equalCardinality = false) {
    output = current;
    // A pair made by order, or a draw of the 2D layer (WeakPairPolicy): the
    // newer step's draw, with the camera rows blended at most.
    const bool flat = WeakPairPolicy() != 0 && FlatLayerDraw(current);
    if (flat || weakPairPolicy != 0) {
        if (!flat && weakPairPolicy == 1) {
            InterpolateVisualVertexUniforms(previous, current, alpha, output.VertexShader.Uniforms, nullptr, nullptr,
                                            true, nullptr, true);
        } else if (flat && weakPairPolicy == 0 && FlatBlendEnabled()) {
            const bool flatPerVertex =
                (strictUnique || equalCardinality) && FlatPerVertexPositionOnly(previous, current);
            bool flatColorPerInst = false;
            bool flatColorPerVert = false;
            const bool flatSameGeo = FlatSameGeometry(previous, current);
            const bool flatColorOnly =
                !flatPerVertex && !flatSameGeo &&
                FlatColorOnlyVertexDiff(previous, current, &flatColorPerInst, &flatColorPerVert);
            const bool flatCompat = flatPerVertex || flatSameGeo || flatColorOnly;
            if (flatCompat) {
                std::array<uint64_t, 2> rows{};
                bool flatPositionRejected = false;
                if (FlatPositionRows(previous, current, rows, strictUnique, flatPerVertex,
                                     &flatPositionRejected, equalCardinality)) {
                    InterpolateVisualVertexUniforms(previous, current, alpha, output.VertexShader.Uniforms, nullptr,
                                                    nullptr, false, &rows, true);
                }
                if (!flatPositionRejected) {
                    InterpolateVisualFragmentUniforms(previous, current, alpha, output.FragmentShader.Uniforms, true);
                    InterpolateVisualBlendConstantColor(previous, current, alpha,
                                                        output.State.OutputMerger.Blend.ConstantColor);
                    bool vtxBlended = false;
                    if (flatColorPerInst &&
                        InterpolateVertexValues(previous, current, alpha, Sm3dlPicaVertexInputRate::PerInstance,
                                                output.VertexBindings)) {
                        vtxBlended = true;
                    }
                    if ((flatPerVertex || flatColorPerVert) &&
                        InterpolateVertexValues(previous, current, alpha, Sm3dlPicaVertexInputRate::PerVertex,
                                                output.VertexBindings)) {
                        vtxBlended = true;
                    }
                    if (vtxBlended) {
                        output.GeometryIdentityAvailable = false;
                    }
                }
            }
        }
        return;
    }
    InterpolateCompatibleVisualRenderState(previous, current, alpha, output.VertexShader.Uniforms,
                                           output.FragmentShader.Uniforms, output.State.Viewport,
                                           output.State.OutputMerger.Blend.ConstantColor, palette, sharedMotion,
                                           weakPairPolicy, true, motionCache);
    InterpolateVisualLightBinding(previous.LightBinding, current.LightBinding, alpha, output.LightBinding, scenePoints);
    const bool perInstanceInterpolated = InterpolateVertexValues(
        previous, current, alpha, Sm3dlPicaVertexInputRate::PerInstance,
        output.VertexBindings);
    bool perVertexInterpolated = false;
    if (PerVertexBlendAllowed(current) && previous.BaseVertex == current.BaseVertex &&
        EqualIndexBytes(previous, current)) {
      perVertexInterpolated = InterpolateVertexValues(
          previous, current, alpha, Sm3dlPicaVertexInputRate::PerVertex,
          output.VertexBindings);
    }
    if (perInstanceInterpolated || perVertexInterpolated) {
      output.GeometryIdentityAvailable = false;
    }
}

bool SampleVisualFrameWithMatching(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                   float alpha, const VisualDrawMatching& matching, Sm3dlPicaVisualFrameSample& output,
                                   const std::vector<VisualDrawDeltaFlags>* drawDeltas = nullptr) {
    output.TopTransfer = current.TopTransfer;
    output.MatchedDraws = matching.StrictUniqueMatches + matching.StrictOrdinalMatches +
                          matching.StructuralOrdinalMatches + matching.PipelineOrdinalMatches;
    output.StrictUniqueMatchedDraws = matching.StrictUniqueMatches;
    output.StrictOrdinalMatchedDraws = matching.StrictOrdinalMatches;
    output.StructuralOrdinalMatchedDraws = matching.StructuralOrdinalMatches;
    output.PipelineOrdinalMatchedDraws = matching.PipelineOrdinalMatches;
    output.InterpolatedDraws = 0;
    output.InterpolatedPerInstanceVertexDraws = 0;
    output.InterpolatedPerVertexDraws = 0;
    output.Draws.resize(current.Draws.size());
    VisualSceneLightInterpolation scenePoints;
    VisualFactoredPaletteSet palettes;
    VisualSampleMotionCache motionCache;
    VisualSampleMotionCache* motionCachePtr = nullptr;
    if (alpha > 0.0F && alpha < 1.0F) {
        VisualPaletteScratch paletteScratch;
        ShareVisualPaletteMotions(previous, current, matching.PreviousByCurrent, palettes, paletteScratch);
        if (!palettes.Motions.empty()) {
            motionCache.Init(palettes, alpha);
            motionCachePtr = &motionCache;
        }
    }

    std::optional<PlaceView> samplePreviousView;
    std::optional<PlaceView> sampleCurrentView;
    bool sampleViewsReady = false;
    for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
        const auto& currentDraw = current.Draws[currentIndex];
        const auto match = matching.PreviousByCurrent[currentIndex];
        auto& sampled = output.Draws[currentIndex];
        if (match.has_value()) {
            const auto& previousDraw = previous.Draws[match->PreviousIndex];
            const auto ensureSampleViews = [&]() {
                if (!sampleViewsReady) {
                    sampleViewsReady = true;
                    const auto prevV = FrameViewRows(previous);
                    const auto currV = FrameViewRows(current);
                    if (prevV) samplePreviousView = InvertPlaceView(*prevV);
                    if (currV) sampleCurrentView = InvertPlaceView(*currV);
                }
            };
            PlaceMove sampleMeasuredMove;
            bool sampleMeasuredMoveAttempted = false;
            const auto getSampleMove = [&]() -> const PlaceMove& {
                if (!sampleMeasuredMoveAttempted) {
                    sampleMeasuredMoveAttempted = true;
                    ensureSampleViews();
                    sampleMeasuredMove =
                        MeasurePairMove(previousDraw, currentDraw, samplePreviousView, sampleCurrentView);
                }
                return sampleMeasuredMove;
            };
            bool textureSwapAllowed = IsStaticMeshTextureSwapPair(previousDraw, currentDraw, match->Kind);
            if (textureSwapAllowed) {
                const PlaceMove& swapMove = getSampleMove();
                const float maxTrans =
                    IsSkeletalCharacterMesh(currentDraw)
                        ? kStaticMeshTextureSwapMaxSkeletalTranslation
                        : kStaticMeshTextureSwapMaxTranslation;
                if (swapMove.Known &&
                    (swapMove.TranslationDistance > maxTrans ||
                     swapMove.ScaleCost > kStaticMeshTextureSwapMaxScaleCost)) {
                    textureSwapAllowed = false;
                }
            }
            bool confidentStencil =
                StencilBlendEnabled() && StencilDraw(currentDraw) &&
                match->Kind == VisualDrawMatchKind::StructuralOrdinal &&
                SameTextureAddresses(previousDraw, currentDraw);
            if (confidentStencil) {
                const PlaceMove& stencilMove = getSampleMove();
                if (!stencilMove.Known || stencilMove.TranslationDistance > 35.0F || stencilMove.ScaleCost > 12.0F) {
                    confidentStencil = false;
                }
            }
            bool stencilScaleSnap = false;
            if (StencilBlendEnabled() && StencilDraw(currentDraw) && StrictMatchKind(match->Kind)) {
                const PlaceMove& stencilMove = getSampleMove();
                if (stencilMove.Known && stencilMove.ScaleCost > 12.0F) {
                    stencilScaleSnap = true;
                }
            }
            const bool dynamicFlatWipe = IsDynamicFlatWipePair(previousDraw, currentDraw, *match);
            const bool dynamicFlatUi = IsDynamicFlatUiPair(previousDraw, currentDraw, *match);
            const bool flatUnique = match->Kind == VisualDrawMatchKind::StrictUnique || dynamicFlatWipe;
            bool nonNw4cJump = false;
            if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) && PlaceJumpRulesEnabled()) {
                std::array<float, 3> ignoredDelta{};
                bool ignoredValid = false;
                nonNw4cJump = NonNw4cDrawTransformJumps(previousDraw, currentDraw, false, {},
                                                        ignoredDelta, ignoredValid);
            }
            const bool weakPair =
                (match->Kind == VisualDrawMatchKind::StructuralOrdinal &&
                 !textureSwapAllowed && !confidentStencil && !dynamicFlatWipe && !dynamicFlatUi) ||
                match->Kind == VisualDrawMatchKind::PipelineOrdinal || nonNw4cJump;
            const bool weakStencil =
                stencilScaleSnap || (!confidentStencil && WeakStencilDraw(previousDraw, currentDraw, match->Kind));
            const VisualFactoredPalette* palette = palettes.empty() ? nullptr : &palettes.Draws[currentIndex];
            const auto* sharedMotion = palette != nullptr ? palettes.MotionOf(*palette) : nullptr;
            InterpolateCompatibleVisualDraw(previousDraw, currentDraw, alpha, sampled, scenePoints,
                                            palette, sharedMotion,
                                            weakPair || WeakParticleDraw(previousDraw, currentDraw, match->Kind) ||
                                                    weakStencil
                                                ? WeakPairPolicy()
                                                : 0,
                                            motionCachePtr, flatUnique, match->EqualCardinality);
            VisualDrawDeltaFlags delta;
            if (drawDeltas != nullptr) {
                delta = (*drawDeltas)[currentIndex];
            } else {
                delta.PerInstanceVertex =
                    InterpolatableVertexValuesDiffer(previousDraw, currentDraw, Sm3dlPicaVertexInputRate::PerInstance);
                delta.PerVertex =
                    PerVertexBlendAllowed(currentDraw) &&
                    previousDraw.BaseVertex == currentDraw.BaseVertex &&
                    EqualIndexBytes(previousDraw, currentDraw) &&
                    InterpolatableVertexValuesDiffer(
                        previousDraw, currentDraw,
                        Sm3dlPicaVertexInputRate::PerVertex);
                delta.VertexUniforms =
                    VertexUniformBlendAllowed(currentDraw) &&
                    ContinuousVertexUniformValuesDiffer(previousDraw,
                                                        currentDraw);
                delta.FragmentUniforms =
                    ContinuousFragmentUniformValuesDiffer(previousDraw,
                                                          currentDraw);
                delta.Viewport = ContinuousViewportValuesDiffer(previousDraw,
                                                                currentDraw);
                delta.BlendConstantColor =
                    previousDraw.State.OutputMerger.Blend.ConstantColor !=
                    currentDraw.State.OutputMerger.Blend.ConstantColor;
                delta.LightBinding =
                    !(previousDraw.HasKnownDefaultLightBinding() &&
                      currentDraw.HasKnownDefaultLightBinding()) &&
                    (previousDraw.LightBinding != currentDraw.LightBinding);
                if (WeakPairPolicy() != 0 &&
                    (weakPair || FlatLayerDraw(currentDraw) ||
                     WeakParticleDraw(previousDraw, currentDraw, match->Kind) || weakStencil)) {
                    const bool isFlat = FlatLayerDraw(currentDraw);
                    const bool weakRecords = WeakParticleDraw(previousDraw, currentDraw, match->Kind) || weakStencil;
                    const bool cameraRows = (weakPair || weakRecords) &&
                                            WeakPairPolicy() == 1 && delta.VertexUniforms && !isFlat;
                    const bool flatStrict = isFlat && !weakPair && !weakRecords && FlatBlendEnabled();
                    const bool flatPerVertexAllowed = flatUnique || match->EqualCardinality;
                    const bool flatPerVertex =
                        flatStrict && flatPerVertexAllowed && FlatPerVertexPositionOnly(previousDraw, currentDraw);
                    bool flatColorPerInst = false;
                    bool flatColorPerVert = false;
                    const bool flatSameGeo = flatStrict && FlatSameGeometry(previousDraw, currentDraw);
                    const bool flatColorOnly =
                        flatStrict && !flatPerVertex && !flatSameGeo &&
                        FlatColorOnlyVertexDiff(previousDraw, currentDraw, &flatColorPerInst, &flatColorPerVert);
                    const bool flatCompat = flatPerVertex || flatSameGeo || flatColorOnly;
                    std::array<uint64_t, 2> flatRows{};
                    bool flatPositionRejected = false;
                    const bool positionRows =
                        flatCompat && FlatPositionRows(previousDraw, currentDraw, flatRows, flatUnique, flatPerVertex,
                                                       &flatPositionRejected, match->EqualCardinality);
                    const bool keepFrag = flatCompat && delta.FragmentUniforms && !flatPositionRejected;
                    const bool keepBlend = flatCompat && delta.BlendConstantColor && !flatPositionRejected;
                    const bool keepViewport = flatCompat && delta.Viewport && !flatPositionRejected;
                    const bool keepPerInst = flatColorPerInst && delta.PerInstanceVertex && !flatPositionRejected;
                    const bool keepPerVert =
                        (flatPerVertex || (flatColorPerVert && delta.PerVertex)) && !flatPositionRejected;
                    delta = {};
                    delta.VertexUniforms = cameraRows || positionRows;
                    delta.VertexUniformsCameraOnly = cameraRows;
                    delta.VertexUniformsPositionOnly = positionRows;
                    delta.FragmentUniforms = keepFrag;
                    delta.BlendConstantColor = keepBlend;
                    delta.Viewport = keepViewport;
                    delta.PerInstanceVertex = keepPerInst;
                    delta.PerVertex = keepPerVert;
                }
                delta.Continuous =
                    delta.PerInstanceVertex || delta.PerVertex ||
                    delta.VertexUniforms || delta.FragmentUniforms ||
                    delta.Viewport || delta.BlendConstantColor || delta.LightBinding;
            }
            if (delta.Continuous) {
                ++output.InterpolatedDraws;
            }
            if (delta.PerInstanceVertex) {
                ++output.InterpolatedPerInstanceVertexDraws;
            }
            if (delta.PerVertex) {
                ++output.InterpolatedPerVertexDraws;
            }
        } else {
            sampled = currentDraw;
            if (!palettes.empty() && palettes.Draws[currentIndex].CarriedIndex >= 0 &&
                InterpolateCarriedVisualDraw(currentDraw, palettes, currentIndex, alpha,
                                             sampled.VertexShader.Uniforms, motionCachePtr))
                ++output.InterpolatedDraws;
        }
    }
    if (output.Draws.empty()) {
        return false;
    }

    output.MemoryFills = current.MemoryFills;
    output.DisplayTransfers = current.DisplayTransfers;
    return true;
}

bool SampleVisualFrameViewWithMatching(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                       float alpha, const VisualDrawMatching& matching,
                                       Sm3dlPicaVisualFrameViewSample& output,
                                       const std::vector<VisualDrawDeltaFlags>& drawDeltas,
                                       const VisualFactoredPaletteSet* preparedPalettes = nullptr,
                                       VisualSampleMotionCache* motionCacheScratch = nullptr) {
    output.TopTransfer = current.TopTransfer;
    output.MemoryFills = current.MemoryFills;
    output.DisplayTransfers = current.DisplayTransfers;
    output.MatchedDraws = matching.StrictUniqueMatches + matching.StrictOrdinalMatches +
                          matching.StructuralOrdinalMatches + matching.PipelineOrdinalMatches;
    output.StrictUniqueMatchedDraws = matching.StrictUniqueMatches;
    output.StrictOrdinalMatchedDraws = matching.StrictOrdinalMatches;
    output.StructuralOrdinalMatchedDraws = matching.StructuralOrdinalMatches;
    output.PipelineOrdinalMatchedDraws = matching.PipelineOrdinalMatches;
    output.InterpolatedDraws = 0;
    output.InterpolatedPerInstanceVertexDraws = 0;
    output.InterpolatedPerVertexDraws = 0;
    output.Draws.resize(current.Draws.size());
    VisualSceneLightInterpolation scenePoints;
    // The factored palettes (prepared once per transition) apply strictly
    // between the endpoints only.
    static const VisualFactoredPaletteSet noPalettes;
    std::optional<VisualFactoredPaletteSet> localPalettes;
    const VisualFactoredPaletteSet* palettesSource = &noPalettes;
    std::optional<VisualSampleMotionCache> localMotionCache;
    VisualSampleMotionCache* motionCachePtr = nullptr;
    if (alpha > 0.0F && alpha < 1.0F) {
        if (preparedPalettes != nullptr) {
            palettesSource = preparedPalettes;
        } else {
            VisualPaletteScratch paletteScratch;
            localPalettes.emplace();
            ShareVisualPaletteMotions(previous, current, matching.PreviousByCurrent, *localPalettes, paletteScratch);
            palettesSource = &*localPalettes;
        }
        if (!palettesSource->Motions.empty()) {
            VisualSampleMotionCache* cache =
                motionCacheScratch != nullptr ? motionCacheScratch : &localMotionCache.emplace();
            cache->Init(*palettesSource, alpha);
            motionCachePtr = cache;
        }
    }
    const auto& palettes = *palettesSource;
    VisualLightingSampleMemo lightingSampleMemo;

    for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
        const auto& currentDraw = current.Draws[currentIndex];
        auto& sampled = output.Draws[currentIndex];
        sampled.BasePlan = &currentDraw;
        sampled.HasVertexBindingOverrides = false;

        const auto match = matching.PreviousByCurrent[currentIndex];
        if (!match.has_value()) {
            sampled.FragmentUniforms.reset();
            sampled.Viewport.reset();
            sampled.BlendConstantColor.reset();
            sampled.LightBinding.reset();
            if (!palettes.empty() && palettes.Draws[currentIndex].CarriedIndex >= 0) {
                sampled.VertexUniforms.emplace(currentDraw.VertexShader.Uniforms);
                sampled.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
                if (InterpolateCarriedVisualDraw(currentDraw, palettes, currentIndex, alpha,
                                                 *sampled.VertexUniforms, motionCachePtr))
                    ++output.InterpolatedDraws;
                else {
                    sampled.VertexUniforms.reset();
                    sampled.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
                }
            } else {
                sampled.VertexUniforms.reset();
                sampled.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
            }
            continue;
        }
        const auto& previousDraw = previous.Draws[match->PreviousIndex];
        const auto& delta = drawDeltas[currentIndex];
        if (delta.LightBinding) {
            auto& light = sampled.LightBinding.has_value()
                              ? *sampled.LightBinding
                              : sampled.LightBinding.emplace();
            InterpolateVisualLightBinding(previousDraw.LightBinding, currentDraw.LightBinding,
                                          alpha, light, scenePoints);
        } else {
            sampled.LightBinding.reset();
        }
        if (delta.VertexUniforms) {
            const VisualFactoredPalette* palette = palettes.empty() ? nullptr : &palettes.Draws[currentIndex];
            const auto* sharedMotion = palette != nullptr ? palettes.MotionOf(*palette) : nullptr;
            if (!delta.VertexUniformsCameraOnly && !delta.VertexUniformsPositionOnly) {
                const bool reused = sampled.VertexUniforms.has_value();
                auto& vu = reused
                               ? *sampled.VertexUniforms
                               : sampled.VertexUniforms.emplace(Sm3dlPicaUninitializedTag{});
                uint32_t nonZeroMask =
                    reused ? sampled.VertexUniformNonZeroPageMask : 0x00FFFFFFU;
                const auto& curVu = currentDraw.VertexShader.Uniforms;
                vu.BooleanMask = curVu.BooleanMask;
                vu.FlipViewport = curVu.FlipViewport;
                vu.CanonicalizeNormquat = curVu.CanonicalizeNormquat;
                vu.PaddingZero = curVu.PaddingZero;
                vu.Integers = curVu.Integers;
                InterpolateVisualVertexUniforms(
                    previousDraw, currentDraw, alpha, vu,
                    palette, sharedMotion, false,
                    nullptr, false, motionCachePtr, &nonZeroMask,
                    delta.ChangedVertexFloatPageMask, &delta.ChangedVertexFloatRows);
                sampled.VertexUniformNonZeroPageMask = nonZeroMask;
            } else {
                const uint32_t curMask =
                    currentDraw.DeferredMetaValid.Value
                        ? currentDraw.VertexFloatUniformNonZeroPageMask
                        : 0x00FFFFFFU;
                const bool reused = sampled.VertexUniforms.has_value();
                auto& vu = reused
                               ? *sampled.VertexUniforms
                               : sampled.VertexUniforms.emplace(Sm3dlPicaUninitializedTag{});
                const uint32_t dstDirtyMask =
                    reused ? sampled.VertexUniformNonZeroPageMask : 0x00FFFFFFU;
                CopyVertexUniformsSparse(vu, currentDraw.VertexShader.Uniforms, curMask, dstDirtyMask);
                std::array<uint64_t, 2> flatRows{};
                const bool flatUnique =
                    match->Kind == VisualDrawMatchKind::StrictUnique ||
                    IsDynamicFlatWipePair(previousDraw, currentDraw, *match);
                const bool flatPerVertexAllowed = flatUnique || match->EqualCardinality;
                const bool flatPerVertexPos =
                    delta.PerVertex && flatPerVertexAllowed && FlatPerVertexPositionOnly(previousDraw, currentDraw);
                const bool flatPosition =
                    delta.VertexUniformsPositionOnly &&
                    FlatPositionRows(previousDraw, currentDraw, flatRows, flatUnique, flatPerVertexPos,
                                     nullptr, match->EqualCardinality);
                InterpolateVisualVertexUniforms(
                    previousDraw, currentDraw, alpha, vu,
                    palette, sharedMotion, delta.VertexUniformsCameraOnly,
                    flatPosition ? &flatRows : nullptr, true, motionCachePtr);
                sampled.VertexUniformNonZeroPageMask =
                    ActiveVertexFloatPageMask(previousDraw, currentDraw);
            }
        } else {
            sampled.VertexUniforms.reset();
            sampled.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
        }
        if (delta.FragmentUniforms) {
            const bool reused = sampled.FragmentUniforms.has_value();
            auto& frag = reused
                             ? *sampled.FragmentUniforms
                             : sampled.FragmentUniforms.emplace(Sm3dlPicaUninitializedTag{});
            const auto& curFrag = currentDraw.FragmentShader.Uniforms;
            frag.AlphaReference = curFrag.AlphaReference;
            frag.ShadowTextureBias = curFrag.ShadowTextureBias;
            frag.ShadowOrthographic = curFrag.ShadowOrthographic;
            if (curFrag.ProgramRevision == kSm3dlPicaProgramUnusedRevision) {
                frag.ProgramRevision = kSm3dlPicaProgramUnusedRevision;
            } else {
                if (!reused || curFrag.ProgramRevision == 0U ||
                    frag.ProgramRevision != curFrag.ProgramRevision) {
                    frag.TevProgram = curFrag.TevProgram;
                    frag.LightingProgram = curFrag.LightingProgram;
                    frag.ProgramRevision = curFrag.ProgramRevision;
                }
                frag.FragmentControl = curFrag.FragmentControl;
                if (!reused || !frag.ProcTexProgram.Lut.SameStorage(curFrag.ProcTexProgram.Lut)) {
                    frag.ProcTexProgram.Lut = curFrag.ProcTexProgram.Lut;
                }
                frag.ProcTexProgram.Registers = curFrag.ProcTexProgram.Registers;
            }
            InterpolateVisualFragmentUniforms(
                previousDraw, currentDraw, alpha, frag, false, &lightingSampleMemo);
        } else {
            sampled.FragmentUniforms.reset();
        }
        if (delta.Viewport) {
            sampled.Viewport.emplace(currentDraw.State.Viewport);
            InterpolateVisualViewport(previousDraw, currentDraw, alpha,
                                      *sampled.Viewport);
        } else {
            sampled.Viewport.reset();
        }
        if (delta.BlendConstantColor) {
            sampled.BlendConstantColor.emplace(currentDraw.State.OutputMerger.Blend.ConstantColor);
            InterpolateVisualBlendConstantColor(
                previousDraw, currentDraw, alpha,
                *sampled.BlendConstantColor);
        } else {
            sampled.BlendConstantColor.reset();
        }
        if ((delta.PerInstanceVertex || delta.PerVertex) && alpha <= 1.0F) {
            const auto& srcBindings = currentDraw.VertexBindings;
            auto& dstBindings = sampled.VertexBindings;
            dstBindings.resize(srcBindings.size());
            for (size_t k = 0; k < srcBindings.size(); ++k) {
                const auto& s = srcBindings[k];
                auto& d = dstBindings[k];
                d.Binding = s.Binding;
                d.ByteStride = s.ByteStride;
                d.InputRate = s.InputRate;
                d.SourcePhysicalAddress = s.SourcePhysicalAddress;
                d.ContentVersion = s.ContentVersion;
                d.ContentVersionAvailable = s.ContentVersionAvailable;
                d.SharedBytes = s.SharedBytes;
                d.SharedBackingVersion = s.SharedBackingVersion;
                d.SharedByteOffset = s.SharedByteOffset;
                d.SharedByteSize = s.SharedByteSize;
                if (s.SharedBytes == nullptr) {
                    d.Bytes.assign(s.Bytes.begin(), s.Bytes.end());
                } else {
                    d.Bytes.clear();
                }
            }
            sampled.HasVertexBindingOverrides = true;
            if (delta.PerInstanceVertex) {
                InterpolateVertexValues(previousDraw, currentDraw, alpha, Sm3dlPicaVertexInputRate::PerInstance,
                                        sampled.VertexBindings);
            }
            if (delta.PerVertex) {
                InterpolateVertexValues(previousDraw, currentDraw, alpha, Sm3dlPicaVertexInputRate::PerVertex,
                                        sampled.VertexBindings);
            }
        }
        if (delta.Continuous) {
            ++output.InterpolatedDraws;
        }
        if (delta.PerInstanceVertex) {
            ++output.InterpolatedPerInstanceVertexDraws;
        }
        if (delta.PerVertex) {
            ++output.InterpolatedPerVertexDraws;
        }
    }
    return !output.Draws.empty();
}

// --- Draws without a partner (Sm3dlPicaVisualTransitionOptions) ---------
//
// A 3x4 affine matrix in double: rows of [R | t], implicit last row 0 0 0 1.
using VisualAffine = std::array<std::array<double, 4>, 3>;

VisualAffine MultiplyAffine(const VisualAffine& left, const VisualAffine& right) {
    VisualAffine out{};
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) {
            double value = c == 3 ? left[r][3] : 0.0;
            for (size_t j = 0; j < 3; ++j) value += left[r][j] * right[j][c];
            out[r][c] = value;
        }
    return out;
}

std::optional<VisualAffine> InvertAffine(const VisualAffine& m) {
    const double a = m[0][0], b = m[0][1], c = m[0][2];
    const double d = m[1][0], e = m[1][1], f = m[1][2];
    const double g = m[2][0], h = m[2][1], i = m[2][2];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!std::isfinite(det) || std::abs(det) < 1.0e-12) return std::nullopt;
    const double inv = 1.0 / det;
    VisualAffine out{};
    out[0] = {(e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv, 0.0};
    out[1] = {(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv, 0.0};
    out[2] = {(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv, 0.0};
    for (size_t r = 0; r < 3; ++r)
        out[r][3] = -(out[r][0] * m[0][3] + out[r][1] * m[1][3] + out[r][2] * m[2][3]);
    return out;
}

VisualAffine ReadAffine(const VisualUniformFloats& floats, size_t first) {
    VisualAffine out{};
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) out[r][c] = floats[first + r][c];
    return out;
}

bool FiniteAffine(const VisualAffine& m) {
    for (const auto& row : m)
        for (const double value : row)
            if (!std::isfinite(value)) return false;
    return true;
}

// The world-to-clip transform without the projection: view rows x model rows.
VisualAffine ComposedViewModel(const Fast::Renderer3ds::PicaVertexTransformLayout& layout,
                               const VisualUniformFloats& floats) {
    return MultiplyAffine(ReadAffine(floats, layout.ViewFirstUniform), ReadAffine(floats, layout.ModelFirstUniform));
}

bool NearAffine(const VisualAffine& left, const VisualAffine& right) {
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c)
            if (std::abs(left[r][c] - right[r][c]) > 1.0e-3) return false;
        const double scale = std::max({1.0, std::abs(left[r][3]), std::abs(right[r][3])});
        if (std::abs(left[r][3] - right[r][3]) > 1.0e-3 * scale) return false;
    }
    return true;
}

const Fast::Renderer3ds::PicaVertexTransformLayout* CarryLayout(const Sm3dlPicaVulkanDrawPlan& draw) {
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || !program->Hooks.Transform.Available()) return nullptr;
    return &program->Hooks.Transform;
}

// config/interp_carry_rows (desktop SM3DL_INTERP_CARRY_ROWS; ON by default since 2026-12-08, B48: the combined sweep
// of all 136 courses found no new kind of fault and its cost was not measurable; "0" in the file or the variable
// turns it off): an
// unpaired draw of the 3D scene whose program has no known model/view/projection layout (the effect
// system's particle batches: 6 vertices a particle, so a batch's vertex count changes whenever a
// particle starts or ends and it loses its partner; billboards without normals) is carried with the
// camera through the title's fixed camera rows (projection c86-c89, view c90-c92) when its program
// reads them. Without it such a draw keeps the newer step's camera in the in-between picture and
// jumps against the scene 30 times a second.
bool CarryCameraRowsConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_carry_rows").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_CARRY_ROWS");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

bool CarryCameraRowsEnabled() {
    const int overrideMode = gCarryCameraRowsOverride.load(std::memory_order_relaxed);
    if (overrideMode >= 0) return overrideMode != 0;
    return CarryCameraRowsConfigured();
}

// config/interp_carry_rows_proj (desktop SM3DL_INTERP_CARRY_ROWS_PROJ; ON by default since 2026-12-08, "0" turns it
// off): an unpaired draw carried with the camera rows must hold the scene camera's projection in those rows. The
// title draws some HUD pieces with the same model program and a fixed HUD camera; moved by the world camera's motion
// they stood beside the coin counter for one in-between picture (B48, World 1-1, laptop 2026-12-08).
bool CarryRowsProjectionConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_carry_rows_proj").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_CARRY_ROWS_PROJ");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/interp_carry_particles (desktop SM3DL_INTERP_CARRY_PARTICLES; ON by default since 2026-12-08, B48, with the
// camera-row carry; "0" turns it off):
// particle programs without the title's camera rows (c86-c92) store a perspective projection in
// c0-c3 and per-particle view-space 3x4 matrices in c32+a0, c33+a0, c34+a0. Discover the exact
// matrix bases reached by the batch's vertices via the CPU vertex evaluator and left-multiply
// each reached matrix by the measured camera motion when c0-c3 is a perspective projection.
bool CarryParticlesConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_carry_particles").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_CARRY_PARTICLES");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

bool CarryParticlesEnabled() {
    const int overrideMode = gCarryParticlesOverride.load(std::memory_order_relaxed);
    if (overrideMode >= 0) return overrideMode != 0;
    return CarryParticlesConfigured();
}

// The camera rows of the title's model shaders, as a layout the carry can use (it reads only the view
// and projection rows).
const Fast::Renderer3ds::PicaVertexTransformLayout& CarryCameraRowsLayout() {
    static const Fast::Renderer3ds::PicaVertexTransformLayout layout = [] {
        Fast::Renderer3ds::PicaVertexTransformLayout rows;
        rows.Operation = Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
        rows.ProjectionFirstUniform = 0x56U;
        rows.ProjectionRowCount = 4U;
        rows.ViewFirstUniform = 0x5AU;
        rows.ViewRowCount = 3U;
        return rows;
    }();
    return layout;
}

// Whether a draw's program reads all seven camera rows on the title of the generic profile.
bool ReadsCameraRows(const Sm3dlPicaVulkanDrawPlan& draw) {
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) || !program || !program->UsesWorldProjectionRows)
        return false;
    const RowMask read = RowsReadByDraw(draw);
    constexpr uint64_t kCameraRowMaskHigh = ((uint64_t{1} << 7U) - 1ULL) << (0x56U - 64U);
    return (read[1] & kCameraRowMaskHigh) == kCameraRowMaskHigh;
}

// The layout an UNPAIRED draw is carried with: its own, or the camera rows (see above).
const Fast::Renderer3ds::PicaVertexTransformLayout* CarryLayoutUnpaired(const Sm3dlPicaVulkanDrawPlan& draw) {
    if (const auto* layout = CarryLayout(draw)) return layout;
    if (CarryCameraRowsEnabled() && ReadsCameraRows(draw)) return &CarryCameraRowsLayout();
    return nullptr;
}

// Perspective projection check on c0-c3 for particle shaders without camera rows:
// rejects screen-space orthographic matrices (e.g. 1/120 with c3 = {0, 0, 0, 1}) while accepting
// both standard and 90-degree rotated 3DS perspective projections (c3 = {0, 0, +/-1, 0}).
bool IsPerspectiveParticleProjection(const VisualUniformFloats& floats) {
    for (size_t r = 0; r < 4U; ++r)
        for (size_t c = 0; c < 4U; ++c)
            if (!std::isfinite(floats[r][c])) return false;
    const auto& c0 = floats[0];
    const auto& c1 = floats[1];
    const auto& c3 = floats[3];
    if (!(std::abs(c3[2]) > 0.1F && std::abs(c3[3]) < 1.0e-3F && std::abs(c3[0]) < 1.0e-3F &&
          std::abs(c3[1]) < 1.0e-3F)) {
        return false;
    }
    const float f0 = std::max(std::abs(c0[0]), std::abs(c0[1]));
    const float f1 = std::max(std::abs(c1[0]), std::abs(c1[1]));
    return f0 > 0.05F && f1 > 0.05F;
}

// Returns a bitmask of matrix base offsets relative to c32 (bit k => 3x4 matrix in rows
// c[32 + k], c[33 + k], c[34 + k]) actually read by this draw's vertices, or 0 if not a
// perspective per-particle matrix draw.
// Why the last CollectParticleMatrixBases call returned 0 (its return site; 0 = it did not), for
// SM3DL_INTERP_UNMATCHED_DUMP.
thread_local int gParticleReject = 0;
// The last camera vote of the unpaired carry (SM3DL_INTERP_UNMATCHED_DUMP).
thread_local size_t gCarryVoteBest = 0;
thread_local size_t gCarryVoters = 0;
thread_local double gCarryDet = 0.0;
thread_local double gCarryDelta0 = 0.0;
thread_local uint64_t gParticleRejectReads = 0;

uint64_t CollectParticleMatrixBases(const Sm3dlPicaVulkanDrawPlan& draw) {
    gParticleReject = 0;
    if (!CarryParticlesEnabled() || !gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) { gParticleReject = 1; return 0ULL; }
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || program->UsesWorldProjectionRows || !program->ProgramWords || program->ProgramWords->empty() ||
        !program->SwizzleWords || program->SwizzleWords->empty()) {
        { gParticleReject = 2; return 0ULL; }
    }
    if (draw.VertexCount == 0U || draw.VertexCount > 1536U || draw.VertexAttributes.empty()) { gParticleReject = 3; return 0ULL; }

    const DrawUniformReads reads = UniformReadsByDraw(draw);
    const uint64_t directOnly0 = reads.Direct[0] & ~reads.Indexed[0];
    const uint64_t directOnly1 = reads.Direct[1] & ~reads.Indexed[1];
    // Program must read c0-c3 directly, read c32-c34 via the address register, and never read c86-c92.
    constexpr uint64_t kCameraRowMaskHigh = ((uint64_t{1} << 7U) - 1ULL) << (0x56U - 64U);
    if ((directOnly0 & 0xFULL) != 0xFULL || ((reads.Indexed[0] >> 32U) & 0x7ULL) != 0x7ULL ||
        (reads.Direct[1] & kCameraRowMaskHigh) != 0ULL) {
        { gParticleReject = 4; return 0ULL; }
    }
    // Perspective or not is decided from the evaluated clip w below, not from the pattern of c0-c3:
    // the game's particle programs feed c0-c3 a vector with permuted components (World 6-1:
    // c3 = {289.706, -1, 0, 0}), so the pattern test (c3 = {0, 0, +/-1, 0}) refused every particle
    // draw of the game (laptop, 2026-12-07). Screen-space draws keep w = 1 and stay refused.
    const auto& floats = draw.VertexShader.Uniforms.Floats;
    for (size_t r = 0; r < 4U; ++r)
        for (size_t c = 0; c < 4U; ++c)
            if (!std::isfinite(floats[r][c])) { gParticleReject = 5; return 0ULL; }
    // Clip w from the program's output map (semantic 3); a program without the map (synthetic tests)
    // falls back to the pattern of c0-c3.
    const auto positionW = program->OutputSemantics[3];
    const bool clipWKnown = positionW[0] < 16U && positionW[1] < 4U;
    if (!clipWKnown && !IsPerspectiveParticleProjection(floats)) { gParticleReject = 23; return 0ULL; }
    bool perspective = !clipWKnown;

    struct ResolvedAttr {
        uint8_t Location = 0U;
        Sm3dlPicaVertexFormat Format = Sm3dlPicaVertexFormat::Float;
        uint8_t ComponentCount = 0U;
        uint16_t ByteOffset = 0U;
        uint16_t ByteStride = 0U;
        std::span<const uint8_t> Bytes;
    };
    std::array<std::array<float, 4>, 16> baseAttrs{};
    for (auto& vec : baseAttrs) vec = {0.0F, 0.0F, 0.0F, 1.0F};
    std::array<ResolvedAttr, 16> perVertexAttrs{};
    size_t perVertexCount = 0U;
    for (const auto& attr : draw.VertexAttributes) {
        if (attr.Location >= 16U) continue;
        const Sm3dlPicaVulkanVertexBinding* matched = nullptr;
        for (const auto& binding : draw.VertexBindings) {
            if (binding.Binding == attr.Binding) {
                matched = &binding;
                break;
            }
        }
        if (matched == nullptr) { gParticleReject = 7; return 0ULL; }
        const auto bytes = matched->ResolvedBytes();
        if (matched->InputRate == Sm3dlPicaVertexInputRate::PerInstance) {
            if (!DecodeParticleVertexAttribute(attr.Format, bytes, attr.ByteOffset, attr.ComponentCount,
                                               baseAttrs[attr.Location])) {
                { gParticleReject = 8; return 0ULL; }
            }
        } else if (perVertexCount < perVertexAttrs.size()) {
            perVertexAttrs[perVertexCount++] = {
                attr.Location, attr.Format, attr.ComponentCount, attr.ByteOffset, matched->ByteStride, bytes,
            };
        }
    }
    if (perVertexCount == 0U) { gParticleReject = 9; return 0ULL; }

    const auto indexBytes = draw.ResolvedIndexBytes();
    const size_t indexElemBytes = draw.IndicesAre16Bit ? 2U : 1U;
    if (draw.Indexed && indexBytes.size() < static_cast<size_t>(draw.VertexCount) * indexElemBytes) {
        { gParticleReject = 10; return 0ULL; }
    }

    std::array<bool, 16> bools{};
    for (size_t i = 0; i < 16U; ++i) bools[i] = ((draw.VertexShader.Uniforms.BooleanMask >> i) & 1U) != 0U;
    std::array<std::array<uint8_t, 4>, 4> ints{};
    for (size_t i = 0; i < 4U; ++i)
        for (size_t c = 0; c < 4U; ++c)
            ints[i][c] = static_cast<uint8_t>(draw.VertexShader.Uniforms.Integers[i][c] & 0xFFU);

    PicaVertexProgramCpuInput cpuIn{};
    cpuIn.Program = *program->ProgramWords;
    cpuIn.Swizzles = *program->SwizzleWords;
    const uint64_t progId = TemporalProgramCpuIdentity(*program);
    cpuIn.ProgramIdentity = progId;
    cpuIn.SwizzleIdentity = progId;
    cpuIn.FloatUniforms = &draw.VertexShader.Uniforms.Floats;
    cpuIn.IntegerUniforms = &ints;
    cpuIn.BooleanUniforms = &bools;
    cpuIn.EntryPoint = program->MainOffset;

    const bool hasHighIndexed = reads.Indexed[1] != 0ULL;
    const unsigned maxRel = hasHighIndexed ? 32U : 64U;
    const uint64_t lowAllowed = (reads.Direct[0] | reads.Indexed[0]) & 0xFFFFFFFFULL;
    uint64_t firstLowReads = ~0ULL;
    uint64_t usedBases = 0ULL;
    uint64_t matrixRows = 0ULL;
    uint64_t extraRows = 0ULL;
    std::array<uint64_t, 24> seenVertices{};
    std::array<std::array<float, 4>, 16> attrs{};

    for (uint32_t i = 0; i < draw.VertexCount; ++i) {
        uint32_t vIndex = i;
        if (draw.Indexed) {
            uint32_t rawIndex = 0U;
            if (draw.IndicesAre16Bit) {
                uint16_t idx16 = 0U;
                std::memcpy(&idx16, indexBytes.data() + static_cast<size_t>(i) * 2U, 2U);
                rawIndex = idx16;
            } else {
                rawIndex = indexBytes[i];
            }
            const int64_t shifted = static_cast<int64_t>(rawIndex) + static_cast<int64_t>(draw.BaseVertex);
            if (shifted < 0 || shifted > 0x7FFFFFFFLL) { gParticleReject = 11; return 0ULL; }
            vIndex = static_cast<uint32_t>(shifted);
            if (vIndex < 1536U) {
                const uint64_t bit = uint64_t{1} << (vIndex & 63U);
                if ((seenVertices[vIndex >> 6U] & bit) != 0ULL) continue;
                seenVertices[vIndex >> 6U] |= bit;
            }
        }
        attrs = baseAttrs;
        for (size_t a = 0; a < perVertexCount; ++a) {
            const auto& attr = perVertexAttrs[a];
            const size_t offset = static_cast<size_t>(vIndex) * attr.ByteStride + attr.ByteOffset;
            if (!DecodeParticleVertexAttribute(attr.Format, attr.Bytes, offset, attr.ComponentCount,
                                               attrs[attr.Location])) {
                { gParticleReject = 12; return 0ULL; }
            }
        }
        std::array<uint64_t, 2> vertexReads{0ULL, 0ULL};
        cpuIn.FloatUniformReads = &vertexReads;
        const auto result = EvaluatePicaVertexProgramOnCpu(cpuIn, attrs);
        if (!result.Completed) { gParticleReject = 13; return 0ULL; }
        if (clipWKnown) {
            const float clipW = result.Outputs[positionW[0]][positionW[1]];
            if (!std::isfinite(clipW)) { gParticleReject = 14; return 0ULL; }
            if (std::abs(clipW - 1.0F) > 1.0e-3F) perspective = true;
        }
        // Rows below c32: only rows the program names (direct, or an indexed base such as the game's
        // c6, read through an index that is 0 for the whole batch), and the same set for every vertex;
        // a set that changes from vertex to vertex is per-particle data the carry would not move.
        const uint64_t lowReads = vertexReads[0] & 0xFFFFFFFFULL;
        if ((lowReads & ~lowAllowed) != 0ULL) { gParticleReject = 15; gParticleRejectReads = vertexReads[0]; return 0ULL; }
        if (firstLowReads == ~0ULL) {
            firstLowReads = lowReads;
        } else if (lowReads != firstLowReads) {
            gParticleReject = 21; gParticleRejectReads = vertexReads[0]; return 0ULL;
        }
        const uint64_t dynLow = (vertexReads[0] & ~directOnly0) >> 32U;
        const uint64_t dynHigh = hasHighIndexed ? 0ULL : (vertexReads[1] & ~directOnly1);
        const uint64_t relMask = dynLow | (dynHigh << 32U);
        if (relMask == 0ULL) { gParticleReject = 16; return 0ULL; }
        const unsigned relBase = static_cast<unsigned>(std::countr_zero(relMask));
        if (relBase + 3U > maxRel) { gParticleReject = 17; return 0ULL; }
        const uint64_t shiftedMask = relMask >> relBase;
        // The three matrix rows from the base, and up to five more rows of the same particle (the
        // game's particle programs read base+0..2 and base+4: mask 0x17); only the matrix is carried.
        if ((shiftedMask & 0x7ULL) != 0x7ULL || (shiftedMask & ~0xFFULL) != 0ULL) { gParticleReject = 18; gParticleRejectReads = relMask; return 0ULL; }
        usedBases |= (uint64_t{1} << relBase);
        matrixRows |= 0x7ULL << relBase;
        extraRows |= relMask & ~(0x7ULL << relBase);
    }
    // Refuse when a row one particle reads beside its matrix is another particle's matrix row.
    if ((matrixRows & extraRows) != 0ULL) { gParticleReject = 22; return 0ULL; }
    if (usedBases == 0ULL || !perspective) { gParticleReject = 19; return 0ULL; }
    // Refuse if any two discovered 3-row matrices overlap.
    if ((usedBases & (usedBases << 1U)) != 0ULL || (usedBases & (usedBases << 2U)) != 0ULL) { gParticleReject = 20; return 0ULL; }
    return usedBases;
}

using VisualProjectionRows = std::array<std::array<float, 4>, 4>;

// Matches a particle draw's c0-c3 projection against the scene camera donor's
// projection rows (c86-c89) up to a component (column) permutation. Returns
// perm such that drawFloats[r][perm[c]] ~= sceneProj[r][c] for all r,c in 0..3.
// Rejects HUD 3D icons rendered by the same particle programs with a fixed HUD
// layout camera (e.g. c3 = {289.706, -1, 0, 0}) and screen-space 1/120 effects,
// while accepting world particles in either standard (x,y,z,w) or permuted
// (e.g. (w,z,y,x)) component order.
std::optional<std::array<uint8_t, 4>> MatchParticleSceneProjection(
    const VisualUniformFloats& drawFloats, const VisualProjectionRows& sceneProj) {
    for (size_t r = 0; r < 4U; ++r) {
        for (size_t c = 0; c < 4U; ++c) {
            if (!std::isfinite(drawFloats[r][c]) || !std::isfinite(sceneProj[r][c])) {
                return std::nullopt;
            }
        }
    }
    // Require sceneProj to be a pure perspective projection: row 3 has exactly
    // one nonzero perspective component and zero baked-in translation.
    size_t wNonZero = 0U;
    for (size_t c = 0; c < 4U; ++c) {
        const float v = std::abs(sceneProj[3][c]);
        if (v > 0.1F) {
            ++wNonZero;
        } else if (v > 1.0e-3F) {
            return std::nullopt;
        }
    }
    if (wNonZero != 1U) return std::nullopt;

    std::array<uint8_t, 4> perm{0U, 1U, 2U, 3U};
    do {
        bool ok = true;
        for (size_t r = 0; r < 4U && ok; ++r) {
            for (size_t c = 0; c < 4U; ++c) {
                const float expected = sceneProj[r][c];
                const float actual = drawFloats[r][perm[c]];
                const float tol = 1.0e-3F * std::max(1.0F, std::abs(expected));
                if (std::abs(actual - expected) > tol) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) return perm;
    } while (std::next_permutation(perm.begin(), perm.end()));
    return std::nullopt;
}

void CarryParticleUniforms(uint64_t basesMask, const std::array<uint8_t, 4>& projPerm, const VisualAffine& motion,
                           bool movedIsPrevious, const VisualProjectionRows& ownProjectionMatch,
                           const VisualProjectionRows& otherProjection, float alpha, VisualUniformFloats& floats) {
    while (basesMask != 0ULL) {
        const unsigned relBase = static_cast<unsigned>(std::countr_zero(basesMask));
        basesMask &= basesMask - 1ULL;
        const size_t base = 32U + static_cast<size_t>(relBase);
        if (base + 3U > floats.size()) continue;
        const auto own = ReadAffine(floats, base);
        if (!FiniteAffine(own)) continue;
        const auto moved = MultiplyAffine(motion, own);
        if (!FiniteAffine(moved)) continue;
        for (size_t r = 0; r < 3U; ++r) {
            for (size_t c = 0; c < 4U; ++c) {
                const float ownValue = floats[base + r][c];
                const float movedValue = static_cast<float>(moved[r][c]);
                floats[base + r][c] = movedIsPrevious
                    ? InterpolateFinite(movedValue, ownValue, alpha)
                    : InterpolateFinite(ownValue, movedValue, alpha);
            }
        }
    }
    if (ownProjectionMatch != otherProjection) {
        for (size_t r = 0; r < 4U; ++r) {
            for (size_t c = 0; c < 4U; ++c) {
                const float ownValue = floats[r][projPerm[c]];
                const float otherValue = otherProjection[r][c];
                floats[r][projPerm[c]] = movedIsPrevious
                    ? InterpolateFinite(otherValue, ownValue, alpha)
                    : InterpolateFinite(ownValue, otherValue, alpha);
            }
        }
    }
}

bool CarryWorldLayer(const Sm3dlPicaVulkanDrawPlan& draw) {
    return draw.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
           draw.Composition.Layer == Sm3dlPicaCompositionLayer::TransparentWorld;
}

// The title of the generic profile (camera rows c86-c92 known) has no composition layers: every draw is
// Unknown (laptop, 2026-12-07). There the unpaired carry takes Unknown draws as the world; each path still
// needs its own proof (the camera rows read, or a particle batch whose c0-c3 matches the scene camera's
// projection), so 2D pieces and HUD 3D icons stay out.
bool CarryTitleUnknownLayer(const Sm3dlPicaVulkanDrawPlan& draw) {
    return gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) &&
           draw.Composition.Layer == Sm3dlPicaCompositionLayer::Unknown;
}

// Non-NW4C 3D titles also leave Composition.Layer == Unknown on
// 3D world draws, while still providing a detected Hooks.Transform layout and
// perspective/depth-tested state (filtered from 2D UI by !NonNw4cFlatOrthoDraw).
bool CarryUnknownWorldLayer(const Sm3dlPicaVulkanDrawPlan& draw) {
    if (draw.Composition.Layer != Sm3dlPicaCompositionLayer::Unknown) return false;
    return gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) || !NonNw4cFlatOrthoDraw(draw);
}

bool CarrySkinned(const Sm3dlPicaVulkanDrawPlan& draw) {
    const auto& skeleton = draw.VertexShader.TemporalProgram->Hooks.Skeleton;
    return skeleton.Available() &&
           (draw.VertexShader.Uniforms.BooleanMask & (1U << skeleton.EnableBooleanUniform)) != 0;
}

bool SameCarryTarget(const Sm3dlPicaVulkanDrawPlan& left, const Sm3dlPicaVulkanDrawPlan& right) {
    const auto& a = left.State.Framebuffer;
    const auto& b = right.State.Framebuffer;
    return a.ColorPhysicalAddress == b.ColorPhysicalAddress && a.DepthPhysicalAddress == b.DepthPhysicalAddress &&
           a.Width == b.Width && a.Height == b.Height && a.ColorFormat == b.ColorFormat &&
           a.DepthFormat == b.DepthFormat && a.Flipped == b.Flipped;
}

VisualProjectionRows ReadProjection(const Fast::Renderer3ds::PicaVertexTransformLayout& layout,
                                    const VisualUniformFloats& floats) {
    VisualProjectionRows rows{};
    for (size_t r = 0; r < 4; ++r) rows[r] = floats[layout.ProjectionFirstUniform + r];
    return rows;
}

// True unless the draw is carried with the camera rows and those rows do not hold the scene camera's projection.
bool CarryRowsProjectionAccepts(const Sm3dlPicaVulkanDrawPlan& draw, const VisualProjectionRows& scene) {
    const int overrideMode = gCarryRowsProjectionOverride.load(std::memory_order_relaxed);
    const bool enabled = overrideMode >= 0 ? overrideMode != 0 : CarryRowsProjectionConfigured();
    if (!enabled || CarryLayout(draw) != nullptr) return true;
    const auto proj = ReadProjection(CarryCameraRowsLayout(), draw.VertexShader.Uniforms.Floats);
    for (size_t r = 0; r < 4U; ++r) {
        for (size_t c = 0; c < 4U; ++c) {
            const float e = scene[r][c];
            if (!(std::abs(proj[r][c] - e) <= 1.0e-3F * std::max(1.0F, std::abs(e)))) return false;
        }
    }
    return true;
}

struct VisualUnmatchedCarry {
    bool Camera = false;
    // previous camera = Forward x current camera, for static world geometry
    // (whether the producer puts the camera in the view or the model rows).
    VisualAffine Forward{};
    VisualAffine Backward{};
    VisualProjectionRows ProjectionPrevious{}, ProjectionCurrent{};
    std::vector<uint8_t> CarryCurrent;  // 0 = none, 1 = layout/camera rows, 2 = particle matrices, 3 = c3-c5 view-model stencil
    struct ParticleCurrentEntry {
        uint32_t Current = 0;
        uint64_t BasesMask = 0ULL;
        std::array<uint8_t, 4> ProjectionPerm{0U, 1U, 2U, 3U};
    };
    std::vector<ParticleCurrentEntry> ParticleCurrent;
    struct Insert {
        uint32_t AfterCurrent = 0;
        uint32_t Previous = 0;
        uint64_t ParticleBases = 0ULL;
        std::array<uint8_t, 4> ProjectionPerm{0U, 1U, 2U, 3U};
    };
    std::vector<Insert> Inserts;  // by AfterCurrent, then previous order
    std::vector<int64_t> CurrentByPrevious;
    struct Candidate {
        VisualAffine Delta{};
        uint32_t Current = 0;
    };
    std::vector<Candidate> Candidates;
    std::vector<uint64_t> CurrentUnpairedPrograms;
    std::vector<uint32_t> RenderedTargets;
    Sm3dlPicaVisualUnmatchedStats Stats;

    void Clear() {
        Camera = false;
        CarryCurrent.clear();
        ParticleCurrent.clear();
        Inserts.clear();
        CurrentUnpairedPrograms.clear();
        RenderedTargets.clear();
        Stats = {};
    }
};

// SM3DL_INTERP_CARRY_DUMP=<file> (desktop): per transition with a measured camera, the chosen motion; per
// carried unpaired draw (camera-rows path), its view rows before and after the move.
std::FILE* CarryDumpFile() {
    static std::FILE* file = [] {
        const char* path = std::getenv("SM3DL_INTERP_CARRY_DUMP");
        return path != nullptr ? std::fopen(path, "w") : nullptr;
    }();
    return file;
}

// SM3DL_INTERP_CARRY_SKIP=<hex>[,<hex>...] (desktop, diagnostics): previous-only draws whose vertex-program key
// starts with one of the given hex prefixes are not carried, to find which carried draw makes a fault (B48).
bool CarrySkipDraw(uint64_t vertexKey) {
    static const std::vector<std::string> prefixes = [] {
        std::vector<std::string> list;
        if (const char* text = std::getenv("SM3DL_INTERP_CARRY_SKIP"); text != nullptr) {
            std::string item;
            for (const char* c = text;; ++c) {
                if (*c == ',' || *c == '\0') {
                    if (!item.empty()) list.push_back(item);
                    item.clear();
                    if (*c == '\0') break;
                } else {
                    item.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*c))));
                }
            }
        }
        return list;
    }();
    if (prefixes.empty()) return false;
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(vertexKey));
    for (const auto& prefix : prefixes) {
        if (std::strncmp(hex, prefix.c_str(), prefix.size()) == 0) return true;
    }
    return false;
}

// Returns true when `draw` is an NW4C rigid/shadow-volume draw storing a
// pre-multiplied View*Model matrix in c3-c5 (not c25-c27 world/bone palette).
bool IsNw4cViewModelC3C5Draw(const Sm3dlPicaVulkanDrawPlan& draw) {
    if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) return false;
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || !program->UsesWorldProjectionRows || program->UsesAddressRegister) return false;
    const DrawUniformReads reads = UniformReadsByDraw(draw);
    constexpr uint64_t kC3C5Mask = uint64_t{0x7U} << 3U;
    constexpr uint64_t kC25C27Mask = uint64_t{0x7U} << 25U;
    if ((reads.Direct[0] & kC3C5Mask) != kC3C5Mask) return false;
    if (((reads.Direct[0] | reads.Indexed[0]) & kC25C27Mask) != 0ULL) return false;
    const auto& floats = draw.VertexShader.Uniforms.Floats;
    if (floats.size() < 0x5DU) return false;
    return InvertAffine(ReadAffine(floats, 3U)).has_value();
}

// Extracts an approximate world-space anchor position for linking rigid
// character attachments (cap, eyes, held items, shadow) to a blinking
// skeletal character on the same transition.
std::optional<std::array<float, 3>> ExtractCarryWorldPos(
    const Sm3dlPicaVulkanDrawPlan& draw, const std::optional<PlaceView>& viewInv) {
    if (!gNw4cViewMatrixUniforms.load(std::memory_order_relaxed)) return std::nullopt;
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || !program->UsesWorldProjectionRows) return std::nullopt;
    const auto& floats = draw.VertexShader.Uniforms.Floats;
    if (floats.size() < 0x5DU) return std::nullopt;
    const DrawUniformReads reads = UniformReadsByDraw(draw);
    constexpr uint64_t kC25C27Mask = uint64_t{0x7U} << 25U;
    if (((reads.Direct[0] | reads.Indexed[0]) & kC25C27Mask) == kC25C27Mask) {
        DrawPlace place;
        const bool ok = ReadsCameraRows(draw)
                            ? MatrixPlaceWorld(&floats[25U], place)
                            : (viewInv.has_value() && MatrixPlace(&floats[25U], *viewInv, place));
        if (ok && place.LinearNorm > 1.0e-4F) {
            return place.Translation;
        }
    }
    constexpr uint64_t kC3C5Mask = uint64_t{0x7U} << 3U;
    if ((reads.Direct[0] & kC3C5Mask) == kC3C5Mask && viewInv.has_value()) {
        DrawPlace place;
        if (MatrixPlace(&floats[3U], *viewInv, place) && place.LinearNorm > 1.0e-4F) {
            return place.Translation;
        }
    }
    return std::nullopt;
}

bool IsNearAnyCarryPos(const std::optional<std::array<float, 3>>& pos,
                       const std::vector<std::array<float, 3>>& anchors,
                       float maxDistSq) noexcept {
    if (!pos.has_value() || anchors.empty()) return false;
    for (const auto& anchor : anchors) {
        const float dx = (*pos)[0] - anchor[0];
        const float dy = (*pos)[1] - anchor[1];
        const float dz = (*pos)[2] - anchor[2];
        if (dx * dx + dy * dy + dz * dz <= maxDistSq) return true;
    }
    return false;
}

// Returns true when `draw` is a skeletal/skinned character mesh (either via
// explicit skeleton hooks or NW4C address-register bone palette indexing).
// Such draws must not be re-inserted as previous-only geometry when they vanish
// on a step (e.g. player invincibility damage blinking), otherwise 1-on/1-off
// 30 Hz blinks distort into 3-on/1-off at 60 FPS.
bool IsCarrySkeletalCharacterDraw(const Sm3dlPicaVulkanDrawPlan& draw) {
    return IsSkeletalCharacterMesh(draw);
}

bool CarryCameraMoved(const VisualAffine& forward) {
    constexpr VisualAffine kIdentity{{{1.0, 0.0, 0.0, 0.0},
                                      {0.0, 1.0, 0.0, 0.0},
                                      {0.0, 0.0, 1.0, 0.0}}};
    return !NearAffine(forward, kIdentity);
}

uint64_t CarryBlinkSignature(const Sm3dlPicaVulkanDrawPlan& draw) {
    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(draw.VertexShader.StateKey);
    mix(draw.FragmentShader.StateKey);
    mix(static_cast<uint64_t>(draw.VertexCount));
    return h;
}

struct CarryBlinkHistory {
    static constexpr size_t kWindow = 4U;
    std::array<std::vector<uint64_t>, kWindow> RecentAppeared{};
    std::array<std::vector<uint64_t>, kWindow> RecentVanished{};
    size_t Slot = 0U;

    void Clear() {
        for (auto& bucket : RecentAppeared) bucket.clear();
        for (auto& bucket : RecentVanished) bucket.clear();
        Slot = 0U;
    }

    [[nodiscard]] bool RecentlyAppeared(uint64_t signature) const {
        for (const auto& bucket : RecentAppeared) {
            if (std::binary_search(bucket.begin(), bucket.end(), signature)) return true;
        }
        return false;
    }

    [[nodiscard]] bool RecentlyVanished(uint64_t signature) const {
        for (const auto& bucket : RecentVanished) {
            if (std::binary_search(bucket.begin(), bucket.end(), signature)) return true;
        }
        return false;
    }

    void BeginStep(std::vector<uint64_t>*& appearedOut, std::vector<uint64_t>*& vanishedOut) noexcept {
        RecentAppeared[Slot].clear();
        RecentVanished[Slot].clear();
        appearedOut = &RecentAppeared[Slot];
        vanishedOut = &RecentVanished[Slot];
    }

    void FinishStep() {
        auto& appeared = RecentAppeared[Slot];
        auto& vanished = RecentVanished[Slot];
        std::sort(appeared.begin(), appeared.end());
        appeared.erase(std::unique(appeared.begin(), appeared.end()), appeared.end());
        std::sort(vanished.begin(), vanished.end());
        vanished.erase(std::unique(vanished.begin(), vanished.end()), vanished.end());
        Slot = (Slot + 1U) % kWindow;
    }

    void RecordStep(std::vector<uint64_t> appeared, std::vector<uint64_t> vanished) {
        std::sort(appeared.begin(), appeared.end());
        appeared.erase(std::unique(appeared.begin(), appeared.end()), appeared.end());
        std::sort(vanished.begin(), vanished.end());
        vanished.erase(std::unique(vanished.begin(), vanished.end()), vanished.end());
        RecentAppeared[Slot] = std::move(appeared);
        RecentVanished[Slot] = std::move(vanished);
        Slot = (Slot + 1U) % kWindow;
    }
};

bool IsMatchedParticleCarryCandidate(const Sm3dlPicaVulkanDrawPlan& draw, uint32_t topInput) {
    if (draw.State.Framebuffer.ColorPhysicalAddress != topInput || draw.State.FlatRows.Known ||
        draw.State.OutputMerger.Stencil.Enabled) {
        return false;
    }
    const auto& program = draw.VertexShader.TemporalProgram;
    if (!program || program->UsesWorldProjectionRows || !program->UsesAddressRegister) {
        return false;
    }
    const bool knownWorld = CarryWorldLayer(draw);
    return knownWorld || (CarryUnknownWorldLayer(draw) && !NonNw4cFlatOrthoDraw(draw));
}

void BuildVisualUnmatchedCarry(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                               const VisualDrawMatching& matching, VisualUnmatchedCarry& carry,
                               const CarryBlinkHistory* blinkHistory = nullptr) {
    carry.Clear();
    carry.Stats.UnmatchedPrevious = matching.UnmatchedPrevious;
    carry.Stats.UnmatchedCurrent = matching.UnmatchedCurrent;
    const uint32_t topInput = current.TopTransfer.InputPhysicalAddress;
    const bool carryParticles = CarryParticlesEnabled();
    const bool nw4cCarry = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed);
    if (matching.UnmatchedPrevious == 0U && matching.UnmatchedCurrent == 0U) {
        bool hasMatchedParticleCandidate = false;
        if (carryParticles && nw4cCarry) {
            for (size_t c = 0; c < current.Draws.size(); ++c) {
                if (matching.PreviousByCurrent[c] && IsMatchedParticleCarryCandidate(current.Draws[c], topInput)) {
                    hasMatchedParticleCandidate = true;
                    break;
                }
            }
        }
        if (!hasMatchedParticleCandidate) return;
    }
    const bool sameTop = previous.TopTransfer.InputPhysicalAddress == topInput;

    // The camera motion: Delta = previous view-model x inverse(current) on
    // matched static world draws (rigid, unskinned, top target). Static
    // geometry all gives the same Delta; moving actors disagree and lose
    // the vote.
    carry.Candidates.clear();
    carry.CurrentByPrevious.assign(previous.Draws.size(), -1);
    struct CarryDeltaMemo {
        bool Valid = false;
        uint8_t ViewFirst = 0xFFU;
        uint8_t ModelFirst = 0xFFU;
        std::array<std::array<float, 4>, 3> PrevView{}, PrevModel{}, CurView{}, CurModel{};
        bool HasDelta = false;
        VisualAffine Delta{};
    } carryMemo;
    struct CameraRowsMemo {
        bool Valid = false;
        std::array<std::array<float, 4>, 3> PrevView{}, CurView{};
        bool HasDelta = false;
        VisualAffine Delta{};
    } cameraRowsMemo;
    const bool cameraFromRows = gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) &&
                                (CarryCameraRowsEnabled() || CarryParticlesEnabled());
    for (size_t c = 0; c < current.Draws.size(); ++c) {
        const auto& match = matching.PreviousByCurrent[c];
        if (!match) continue;
        carry.CurrentByPrevious[match->PreviousIndex] = static_cast<int64_t>(c);
        const auto& cur = current.Draws[c];
        const auto& prev = previous.Draws[match->PreviousIndex];
        const auto* layout = CarryLayout(cur);
        const auto* previousLayout = CarryLayout(prev);
        // No program of this title gets a detected transform layout (Hooks.Transform: op=0 for every
        // program, laptop 2026-12-07), so there was never a camera candidate and the unpaired carry never
        // ran. A pair whose programs read the title's camera rows (c86-c92) gives the camera's motion
        // from its view rows alone: previous view times the inverse of the current view.
        if (layout == nullptr && previousLayout == nullptr && cameraFromRows && ReadsCameraRows(cur) &&
            ReadsCameraRows(prev) &&
            (cur.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld || CarryTitleUnknownLayer(cur)) &&
            (prev.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld || CarryTitleUnknownLayer(prev)) &&
            cur.State.Framebuffer.ColorPhysicalAddress == topInput) {
            const auto& prevFloats = prev.VertexShader.Uniforms.Floats;
            const auto& curFloats = cur.VertexShader.Uniforms.Floats;
            if (cameraRowsMemo.Valid &&
                Sm3dlPicaBytesEqualFixed16<48U>(cameraRowsMemo.PrevView.data(), &prevFloats[0x5AU]) &&
                Sm3dlPicaBytesEqualFixed16<48U>(cameraRowsMemo.CurView.data(), &curFloats[0x5AU])) {
                if (cameraRowsMemo.HasDelta) {
                    carry.Candidates.push_back({cameraRowsMemo.Delta, static_cast<uint32_t>(c)});
                }
                continue;
            }
            bool hasDelta = false;
            VisualAffine delta{};
            const auto viewNow = InvertAffine(ReadAffine(curFloats, 0x5AU));
            if (viewNow) {
                delta = MultiplyAffine(ReadAffine(prevFloats, 0x5AU), *viewNow);
                hasDelta = FiniteAffine(delta);
            }
            cameraRowsMemo.Valid = true;
            std::memcpy(cameraRowsMemo.PrevView.data(), &prevFloats[0x5AU], 3U * 16U);
            std::memcpy(cameraRowsMemo.CurView.data(), &curFloats[0x5AU], 3U * 16U);
            cameraRowsMemo.HasDelta = hasDelta;
            cameraRowsMemo.Delta = delta;
            if (hasDelta) {
                carry.Candidates.push_back({delta, static_cast<uint32_t>(c)});
            }
            continue;
        }
        const bool curWorldLayer =
            cur.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
            (CarryUnknownWorldLayer(cur) && !NonNw4cFlatOrthoDraw(cur));
        const bool prevWorldLayer =
            prev.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld ||
            (CarryUnknownWorldLayer(prev) && !NonNw4cFlatOrthoDraw(prev));
        if (layout == nullptr || previousLayout == nullptr || !(*layout == *previousLayout) ||
            !curWorldLayer || !prevWorldLayer || CarrySkinned(cur) ||
            CarrySkinned(prev) || cur.State.Framebuffer.ColorPhysicalAddress != topInput)
            continue;
        const auto& prevFloats = prev.VertexShader.Uniforms.Floats;
        const auto& curFloats = cur.VertexShader.Uniforms.Floats;
        const bool inBounds = layout->ViewFirstUniform + 3U <= prevFloats.size() &&
                              layout->ModelFirstUniform + 3U <= prevFloats.size();
        if (inBounds && carryMemo.Valid &&
            carryMemo.ViewFirst == layout->ViewFirstUniform &&
            carryMemo.ModelFirst == layout->ModelFirstUniform &&
            Sm3dlPicaBytesEqualFixed16<48U>(carryMemo.PrevView.data(), &prevFloats[layout->ViewFirstUniform]) &&
            Sm3dlPicaBytesEqualFixed16<48U>(carryMemo.PrevModel.data(), &prevFloats[layout->ModelFirstUniform]) &&
            Sm3dlPicaBytesEqualFixed16<48U>(carryMemo.CurView.data(), &curFloats[layout->ViewFirstUniform]) &&
            Sm3dlPicaBytesEqualFixed16<48U>(carryMemo.CurModel.data(), &curFloats[layout->ModelFirstUniform])) {
            if (carryMemo.HasDelta) {
                carry.Candidates.push_back({carryMemo.Delta, static_cast<uint32_t>(c)});
            }
            continue;
        }
        const auto now = ComposedViewModel(*layout, curFloats);
        const auto inverse = InvertAffine(now);
        bool hasDelta = false;
        VisualAffine delta{};
        if (inverse) {
            delta = MultiplyAffine(ComposedViewModel(*layout, prevFloats), *inverse);
            hasDelta = FiniteAffine(delta);
        }
        if (inBounds) {
            carryMemo.Valid = true;
            carryMemo.ViewFirst = layout->ViewFirstUniform;
            carryMemo.ModelFirst = layout->ModelFirstUniform;
            std::memcpy(carryMemo.PrevView.data(), &prevFloats[layout->ViewFirstUniform], 3U * 16U);
            std::memcpy(carryMemo.PrevModel.data(), &prevFloats[layout->ModelFirstUniform], 3U * 16U);
            std::memcpy(carryMemo.CurView.data(), &curFloats[layout->ViewFirstUniform], 3U * 16U);
            std::memcpy(carryMemo.CurModel.data(), &curFloats[layout->ModelFirstUniform], 3U * 16U);
            carryMemo.HasDelta = hasDelta;
            carryMemo.Delta = delta;
        }
        if (hasDelta) {
            carry.Candidates.push_back({delta, static_cast<uint32_t>(c)});
        }
    }
    // Vote over at most 48 evenly spaced candidates.
    const size_t total = carry.Candidates.size();
    const size_t step = std::max<size_t>(1U, (total + 47U) / 48U);
    size_t bestVotes = 0, best = 0, voters = 0;
    if (total > 0U) {
        bool unanimous = true;
        const auto& firstDelta = carry.Candidates[0].Delta;
        for (size_t i = 0; i < total; i += step) {
            ++voters;
            if (unanimous && i != 0U &&
                std::memcmp(&carry.Candidates[i].Delta, &firstDelta, sizeof(VisualAffine)) != 0) {
                unanimous = false;
            }
        }
        if (unanimous) {
            best = 0U;
            bestVotes = voters;
        } else {
            for (size_t i = 0; i < total; i += step) {
                size_t votes = 0;
                for (size_t j = 0; j < total; j += step)
                    if (NearAffine(carry.Candidates[i].Delta, carry.Candidates[j].Delta)) ++votes;
                if (votes > bestVotes) {
                    bestVotes = votes;
                    best = i;
                }
            }
        }
    }
    gCarryVoteBest = bestVotes;
    gCarryVoters = voters;
    if (!carry.Candidates.empty()) {
        const auto& m = carry.Candidates[best].Delta;
        gCarryDet = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        gCarryDelta0 = m[0][0];
    }
    if (bestVotes >= 2U && bestVotes * 3U >= voters) {
        const auto backward = InvertAffine(carry.Candidates[best].Delta);
        if (backward) {
            carry.Camera = true;
            carry.Forward = carry.Candidates[best].Delta;
            carry.Backward = *backward;
            const auto& donor = current.Draws[carry.Candidates[best].Current];
            const auto& donorPrevious =
                previous.Draws[matching.PreviousByCurrent[carry.Candidates[best].Current]->PreviousIndex];
            const auto* donorLayout = CarryLayout(donor);
            const auto& layout = donorLayout != nullptr ? *donorLayout : CarryCameraRowsLayout();
            carry.ProjectionCurrent = ReadProjection(layout, donor.VertexShader.Uniforms.Floats);
            carry.ProjectionPrevious = ReadProjection(layout, donorPrevious.VertexShader.Uniforms.Floats);
        }
    }
    carry.Stats.CameraMeasured = carry.Camera;
    if (std::FILE* dump = CarryDumpFile(); dump != nullptr && carry.Camera) {
        const auto& d = carry.Forward;
        std::fprintf(dump, "carry seq %llu forward %g %g %g %g | %g %g %g %g | %g %g %g %g votes=%zu/%zu donor=%u\n",
                     static_cast<unsigned long long>(current.Sequence), d[0][0], d[0][1], d[0][2], d[0][3], d[1][0],
                     d[1][1], d[1][2], d[1][3], d[2][0], d[2][1], d[2][2], d[2][3], gCarryVoteBest, gCarryVoters,
                     carry.Candidates[best].Current);
    }

    constexpr float kBlinkAttachmentRadiusSq = 160.0F * 160.0F;
    std::optional<PlaceView> curViewInv;
    std::optional<PlaceView> prevViewInv;
    std::vector<std::array<float, 3>> curUnmatchedSkeletalPos;
    if (nw4cCarry && matching.UnmatchedCurrent != 0U) {
        for (size_t c = 0; c < current.Draws.size(); ++c) {
            if (matching.PreviousByCurrent[c]) continue;
            const auto& draw = current.Draws[c];
            if (draw.State.Framebuffer.ColorPhysicalAddress != topInput) continue;
            if (!IsCarrySkeletalCharacterDraw(draw)) continue;
            if (!curViewInv.has_value()) {
                if (const auto v = FrameViewRows(current)) curViewInv = InvertPlaceView(*v);
            }
            if (const auto pos = ExtractCarryWorldPos(draw, curViewInv)) {
                curUnmatchedSkeletalPos.push_back(*pos);
            }
        }
    }

    const bool matchedParticleCameraMoving =
        carryParticles && nw4cCarry && carry.Camera &&
        (CarryCameraMoved(carry.Forward) || carry.ProjectionCurrent != carry.ProjectionPrevious);
    carry.CarryCurrent.assign(current.Draws.size(), 0U);
    for (size_t c = 0; c < current.Draws.size(); ++c) {
        const auto& draw = current.Draws[c];
        if (matching.PreviousByCurrent[c]) {
            // Matched NW4C particle batches (e.g. steady-state torch flames whose
            // vertex count does not change between 30 Hz steps) have
            // !UsesWorldProjectionRows so VertexUniformBlendAllowed() is false.
            // Without camera-carrying their view-space particle matrices, they stay
            // at View(1.0) on alpha=0.5 frames while the world and glow halos sit at
            // View(0.5), causing flames to oscillate left/right off braziers during
            // camera motion. Carry them with the same scene-projection + matrix-base
            // proof used for unpaired particles (HUD 3D icons and 1/120 effects stay
            // excluded).
            if (matchedParticleCameraMoving && IsMatchedParticleCarryCandidate(draw, topInput)) {
                const auto projPerm =
                    MatchParticleSceneProjection(draw.VertexShader.Uniforms.Floats, carry.ProjectionCurrent);
                if (projPerm) {
                    const uint64_t bases = CollectParticleMatrixBases(draw);
                    if (bases != 0ULL) {
                        carry.CarryCurrent[c] = 2U;
                        carry.ParticleCurrent.push_back({static_cast<uint32_t>(c), bases, *projPerm});
                    }
                }
            }
            continue;
        }
        // On this title every draw has layer Unknown, and the two particle programs
        // (4f045738..., e610d159...) also draw HUD 3D icons (clock, Star Medals) with
        // a fixed HUD camera (c3 = {289.706, -1, 0, 0}). MatchParticleSceneProjection
        // verifies c0-c3 equals the scene camera donor's projection (c86-c89) up to
        // component permutation before the CPU vertex evaluator runs, accepting world
        // particles and rejecting HUD 3D icons and screen-space 1/120 effects in O(1).
        const bool knownWorld = CarryWorldLayer(draw);
        if ((!knownWorld && (!CarryUnknownWorldLayer(draw) || NonNw4cFlatOrthoDraw(draw))) ||
            draw.State.Framebuffer.ColorPhysicalAddress != topInput)
            continue;
        // Damage-blinking consistency: on blink-off -> blink-on frames, do not
        // camera-carry newly appeared skeletal characters or their attached rigid
        // sub-draws (eyes, cap, tail, held items, shadow) to View(0.5)*Model(1.0),
        // which snaps Mario forward half a step relative to the camera on blink-on.
        if (IsCarrySkeletalCharacterDraw(draw)) {
            continue;
        }
        if (blinkHistory != nullptr && blinkHistory->RecentlyVanished(CarryBlinkSignature(draw))) {
            continue;
        }
        if (!curUnmatchedSkeletalPos.empty() &&
            IsNearAnyCarryPos(ExtractCarryWorldPos(draw, curViewInv), curUnmatchedSkeletalPos,
                              kBlinkAttachmentRadiusSq)) {
            continue;
        }
        // Stencil draws in CarryCurrent: skip non-writing stencil-test passes,
        // and carry view-space c3-c5 shadow volumes via carry.Forward so newly
        // appeared block shadow volumes sit at View(0.5)*Model(1.0) instead of
        // teleporting by the camera delta.
        if (draw.State.OutputMerger.Stencil.Enabled) {
            if (!IsStencilWriteDraw(draw)) {
                continue;
            }
            if (CarryLayout(draw) == nullptr && nw4cCarry && IsNw4cViewModelC3C5Draw(draw)) {
                if (!carry.Camera) {
                    ++carry.Stats.WithoutCamera;
                    continue;
                }
                if (!CarryRowsProjectionAccepts(draw, carry.ProjectionCurrent)) {
                    ++carry.Stats.RowsProjectionRejected;
                    continue;
                }
                carry.CarryCurrent[c] = 3U;
                ++carry.Stats.CarriedCurrent;
                continue;
            }
        }
        if (CarryLayoutUnpaired(draw) != nullptr) {
            if (!carry.Camera) {
                ++carry.Stats.WithoutCamera;
                continue;
            }
            if (!CarryRowsProjectionAccepts(draw, carry.ProjectionCurrent)) {
                ++carry.Stats.RowsProjectionRejected;
                continue;
            }
            carry.CarryCurrent[c] = 1U;
            ++carry.Stats.CarriedCurrent;
            continue;
        }
        if (carryParticles) {
            if (!carry.Camera) {
                if (knownWorld && CollectParticleMatrixBases(draw) != 0ULL) ++carry.Stats.WithoutCamera;
                continue;
            }
            const auto projPerm =
                MatchParticleSceneProjection(draw.VertexShader.Uniforms.Floats, carry.ProjectionCurrent);
            if (!projPerm) continue;
            const uint64_t bases = CollectParticleMatrixBases(draw);
            if (bases != 0ULL) {
                carry.CarryCurrent[c] = 2U;
                carry.ParticleCurrent.push_back({static_cast<uint32_t>(c), bases, *projPerm});
                ++carry.Stats.CarriedCurrent;
            }
        }
    }
    // Keep CarryCurrent identical across complementary stencil shadow-volume
    // write pairs so one half never camera-carries while its partner snaps.
    {
        static thread_local std::vector<size_t> carryStencilWrites;
        static thread_local std::vector<uint8_t> carryStencilPaired;
        carryStencilWrites.clear();
        for (size_t c = 0U; c < current.Draws.size(); ++c) {
            if (!matching.PreviousByCurrent[c] && IsStencilShadowVolumeWriteDraw(current.Draws[c])) {
                carryStencilWrites.push_back(c);
            }
        }
        if (carryStencilWrites.size() >= 2U) {
            carryStencilPaired.assign(carryStencilWrites.size(), 0U);
            for (size_t i = 0U; i < carryStencilWrites.size(); ++i) {
                if (carryStencilPaired[i] != 0U) continue;
                const size_t a = carryStencilWrites[i];
                for (size_t j = i + 1U; j < carryStencilWrites.size(); ++j) {
                    if (carryStencilPaired[j] != 0U) continue;
                    const size_t b = carryStencilWrites[j];
                    if (AreCoupledStencilVolumePair(current.Draws[a], current.Draws[b])) {
                        carryStencilPaired[i] = 1U;
                        carryStencilPaired[j] = 1U;
                        if (carry.CarryCurrent[a] != carry.CarryCurrent[b]) {
                            if (carry.CarryCurrent[a] != 0U && carry.Stats.CarriedCurrent > 0U) {
                                --carry.Stats.CarriedCurrent;
                            }
                            if (carry.CarryCurrent[b] != 0U && carry.Stats.CarriedCurrent > 0U) {
                                --carry.Stats.CarriedCurrent;
                            }
                            carry.CarryCurrent[a] = 0U;
                            carry.CarryCurrent[b] = 0U;
                        }
                        break;
                    }
                }
            }
        }
    }
    // Leading previous-only draws have no previous neighbour: they go after
    // the partner of the first matched draw instead (never before it: the
    // target's clear runs at that draw), one draw later than in the game.
    int64_t firstMatched = -1;
    for (size_t p = 0; p < previous.Draws.size() && firstMatched < 0; ++p)
        firstMatched = carry.CurrentByPrevious[p];
    int64_t anchor = firstMatched;
    // Programs of this step's unpaired draws: a previous-only draw of one of them was REPLACED (an effect's
    // flames or smoke are new batches every step), not removed; inserted, the in-between picture showed both
    // steps' batches (doubled smoke and flames, laptop 2026-12-08). Only draws whose program has no unpaired
    // draw now are inserted.
    auto& currentUnpairedPrograms = carry.CurrentUnpairedPrograms;
    currentUnpairedPrograms.clear();
    for (size_t c = 0; c < current.Draws.size(); ++c) {
        if (!matching.PreviousByCurrent[c] &&
            current.Draws[c].State.Framebuffer.ColorPhysicalAddress == topInput) {
            currentUnpairedPrograms.push_back(current.Draws[c].VertexShader.StateKey);
        }
    }
    std::sort(currentUnpairedPrograms.begin(), currentUnpairedPrograms.end());
    // Colour and depth targets that either step renders into, and texture-copy outputs (built on first use). A previous-only draw that
    // samples one of them reads a texture rendered during the frame; when the in-between picture is drawn that texture holds
    // the NEWER step's contents (a shadow texture, a copy of the picture), so the inserted draw shows the wrong
    // thing: B48, sweep sw87rows, course 0x26's dark band on the grass and 0x51's puff drawn as a gray shape,
    // both in in-between pictures only. Such draws are not inserted.
    auto& renderedTargets = carry.RenderedTargets;
    renderedTargets.clear();
    bool renderedTargetsBuilt = false;
    const auto samplesRenderedTarget = [&](const Sm3dlPicaVulkanDrawPlan& draw) {
        bool anyTexture = false;
        for (const auto& texture : draw.State.Textures) anyTexture = anyTexture || texture.Enabled;
        if (!anyTexture) return false;
        if (!renderedTargetsBuilt) {
            renderedTargetsBuilt = true;
            renderedTargets.reserve(2U * (previous.Draws.size() + current.Draws.size()) + previous.DisplayTransfers.size() +
                                    current.DisplayTransfers.size());
            for (const auto* frame : {&previous, &current}) {
                for (const auto& other : frame->Draws) {
                    renderedTargets.push_back(other.State.Framebuffer.ColorPhysicalAddress);
                    // A depth buffer sampled as a texture is just as stale (a texture may sit on any memory).
                    renderedTargets.push_back(other.State.Framebuffer.DepthPhysicalAddress);
                }
                // A copy of the picture (display transfer or texture copy) into texture memory.
                for (const auto& transfer : frame->DisplayTransfers)
                    renderedTargets.push_back(transfer.OutputPhysicalAddress);
            }
            std::sort(renderedTargets.begin(), renderedTargets.end());
            renderedTargets.erase(std::unique(renderedTargets.begin(), renderedTargets.end()), renderedTargets.end());
            // Address 0 means "no target" (a draw without a depth buffer): never a match.
            if (!renderedTargets.empty() && renderedTargets.front() == 0U) renderedTargets.erase(renderedTargets.begin());
        }
        for (const auto& texture : draw.State.Textures) {
            if (texture.Enabled &&
                std::binary_search(renderedTargets.begin(), renderedTargets.end(), texture.PhysicalAddress))
                return true;
        }
        return false;
    };
    // Re-inserting previous-only draws exists to cover static world geometry
    // that left the frustum on a moving camera. When the camera did not move,
    // any draw missing from `current` was intentionally hidden or despawned by
    // gameplay (invincibility blinking, collected items, broken blocks), so
    // leave `current`'s exact visibility untouched.
    const bool allowPreviousInsert = carry.Camera && CarryCameraMoved(carry.Forward);
    std::vector<std::array<float, 3>> prevUnmatchedSkeletalPos;
    if (allowPreviousInsert && nw4cCarry) {
        for (size_t p = 0; p < previous.Draws.size(); ++p) {
            if (carry.CurrentByPrevious[p] >= 0) continue;
            const auto& draw = previous.Draws[p];
            if (draw.State.Framebuffer.ColorPhysicalAddress != topInput) continue;
            if (!IsCarrySkeletalCharacterDraw(draw)) continue;
            if (!prevViewInv.has_value()) {
                if (const auto v = FrameViewRows(previous)) prevViewInv = InvertPlaceView(*v);
            }
            if (const auto pos = ExtractCarryWorldPos(draw, prevViewInv)) {
                prevUnmatchedSkeletalPos.push_back(*pos);
            }
        }
    }
    for (size_t p = 0; allowPreviousInsert && p < previous.Draws.size(); ++p) {
        if (carry.CurrentByPrevious[p] >= 0) {
            anchor = carry.CurrentByPrevious[p];
            continue;
        }
        if (std::binary_search(currentUnpairedPrograms.begin(), currentUnpairedPrograms.end(),
                               previous.Draws[p].VertexShader.StateKey)) {
            continue;
        }
        const auto& draw = previous.Draws[p];
        if (IsCarrySkeletalCharacterDraw(draw)) {
            continue;
        }
        if (blinkHistory != nullptr && blinkHistory->RecentlyAppeared(CarryBlinkSignature(draw))) {
            continue;
        }
        if (!prevUnmatchedSkeletalPos.empty() &&
            IsNearAnyCarryPos(ExtractCarryWorldPos(draw, prevViewInv), prevUnmatchedSkeletalPos,
                              kBlinkAttachmentRadiusSq)) {
            continue;
        }
        const bool knownWorld = CarryWorldLayer(draw);
        if ((!knownWorld && (!CarryUnknownWorldLayer(draw) || NonNw4cFlatOrthoDraw(draw))) || !sameTop ||
            draw.State.Framebuffer.ColorPhysicalAddress != topInput)
            continue;
        // A previous-only draw that uses the stencil buffer is part of the previous step's stencil shadow (the
        // game draws the shadow volume into the stencil buffer, then darkens where it is set). Moved into the
        // in-between picture, its volume marks the stencil for the CURRENT step's darkening pass, which shades
        // the wrong area: B48, laptop 2026-12-08, sweep sw87rows courses 0x26 (dark band on the grass), 0x51 and
        // 0x02 (gray shapes), all from vertex program 0d139fdf36eb6d45 with stencil on (c26-diag dump). Such
        // draws are not inserted.
        if (draw.State.OutputMerger.Stencil.Enabled) {
            if (std::FILE* dump = CarryDumpFile(); dump != nullptr) {
                std::fprintf(dump,
                             "  skipped seq %llu prev=%zu vkey=%016llx fkey=%016llx vertices=%u (stencil: part of "
                             "the previous step's shadow)\n",
                             static_cast<unsigned long long>(current.Sequence), p,
                             static_cast<unsigned long long>(draw.VertexShader.StateKey),
                             static_cast<unsigned long long>(draw.FragmentShader.StateKey),
                             static_cast<unsigned>(draw.VertexCount));
            }
            continue;
        }
        if (samplesRenderedTarget(draw)) {
            if (std::FILE* dump = CarryDumpFile(); dump != nullptr) {
                std::fprintf(dump,
                             "  skipped seq %llu prev=%zu vkey=%016llx fkey=%016llx vertices=%u (samples a texture "
                             "rendered during the frame: %08x,%08x,%08x)\n",
                             static_cast<unsigned long long>(current.Sequence), p,
                             static_cast<unsigned long long>(draw.VertexShader.StateKey),
                             static_cast<unsigned long long>(draw.FragmentShader.StateKey),
                             static_cast<unsigned>(draw.VertexCount),
                             draw.State.Textures[0].Enabled ? draw.State.Textures[0].PhysicalAddress : 0U,
                             draw.State.Textures[1].Enabled ? draw.State.Textures[1].PhysicalAddress : 0U,
                             draw.State.Textures[2].Enabled ? draw.State.Textures[2].PhysicalAddress : 0U);
            }
            continue;
        }
        uint64_t particleBases = 0ULL;
        std::array<uint8_t, 4> particleProjPerm{0U, 1U, 2U, 3U};
        if (CarryLayoutUnpaired(draw) == nullptr) {
            if (!carryParticles) continue;
            if (!carry.Camera) {
                if (knownWorld && CollectParticleMatrixBases(draw) != 0ULL) ++carry.Stats.WithoutCamera;
                continue;
            }
            const auto projPerm =
                MatchParticleSceneProjection(draw.VertexShader.Uniforms.Floats, carry.ProjectionPrevious);
            if (!projPerm) continue;
            particleBases = CollectParticleMatrixBases(draw);
            if (particleBases == 0ULL) continue;
            particleProjPerm = *projPerm;
        }
        // After the current partner of its previous neighbour, on the same
        // target: the target's clear (a fill before the first draw) has run.
        if (!carry.Camera || anchor < 0 ||
            !SameCarryTarget(draw, current.Draws[static_cast<size_t>(anchor)])) {
            ++carry.Stats.WithoutCamera;
            continue;
        }
        if (particleBases == 0ULL && !CarryRowsProjectionAccepts(draw, carry.ProjectionPrevious)) {
            ++carry.Stats.RowsProjectionRejected;
            if (std::FILE* dump = CarryDumpFile(); dump != nullptr) {
                std::fprintf(dump, "  skipped seq %llu prev=%zu vkey=%016llx vertices=%u (camera rows without the "
                             "scene camera's projection)\n",
                             static_cast<unsigned long long>(current.Sequence), p,
                             static_cast<unsigned long long>(draw.VertexShader.StateKey),
                             static_cast<unsigned>(draw.VertexCount));
            }
            continue;
        }
        if (CarrySkipDraw(draw.VertexShader.StateKey)) {
            if (std::FILE* dump = CarryDumpFile(); dump != nullptr) {
                std::fprintf(dump, "  skipped seq %llu prev=%zu vkey=%016llx vertices=%u (SM3DL_INTERP_CARRY_SKIP)\n",
                             static_cast<unsigned long long>(current.Sequence), p,
                             static_cast<unsigned long long>(draw.VertexShader.StateKey),
                             static_cast<unsigned>(draw.VertexCount));
            }
            continue;
        }
        carry.Inserts.push_back(
            {static_cast<uint32_t>(anchor), static_cast<uint32_t>(p), particleBases, particleProjPerm});
        ++carry.Stats.InsertedPrevious;
        // SM3DL_INTERP_CARRY_DUMP: every previous-only draw put into the in-between picture (B48; the dark band
        // of course 0x26 in sweep sw87rows appears in in-between pictures only).
        if (std::FILE* dump = CarryDumpFile(); dump != nullptr) {
            // Textures, and how many of them start at a colour target that a draw of either step renders into
            // (a texture rendered during the frame: the in-between picture would sample the newer step's).
            uint32_t tex[3] = {0U, 0U, 0U};
            int renderedTextures = 0;
            for (size_t t = 0; t < draw.State.Textures.size(); ++t) {
                const auto& texture = draw.State.Textures[t];
                if (!texture.Enabled) continue;
                tex[t] = texture.PhysicalAddress;
                bool rendered = false;
                for (const auto* frame : {&previous, &current}) {
                    for (const auto& other : frame->Draws) {
                        if (other.State.Framebuffer.ColorPhysicalAddress == texture.PhysicalAddress) {
                            rendered = true;
                            break;
                        }
                    }
                    if (rendered) break;
                }
                renderedTextures += rendered ? 1 : 0;
            }
            // Its projection rows against the scene camera's (the donor's): a HUD piece drawn with its own fixed
            // camera reads the same rows with other values (B48's leftover by the coin counter).
            const auto* used = CarryLayoutUnpaired(draw);
            int projMatch = -1;
            float projDiag[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            if (used != nullptr && particleBases == 0ULL) {
                const auto proj = ReadProjection(*used, draw.VertexShader.Uniforms.Floats);
                projMatch = 1;
                for (size_t r = 0; r < 4U; ++r) {
                    projDiag[r] = proj[r][r];
                    for (size_t c = 0; c < 4U; ++c) {
                        const float e = carry.ProjectionPrevious[r][c];
                        if (!(std::abs(proj[r][c] - e) <= 1.0e-3F * std::max(1.0F, std::abs(e)))) projMatch = 0;
                    }
                }
            }
            std::fprintf(dump,
                         "  inserted seq %llu prev=%zu after_cur=%lld vkey=%016llx fkey=%016llx vertices=%u layer=%d "
                         "blend=%d stencil=%d depth_write=%d particle=%d tex=%08x,%08x,%08x rendered_tex=%d "
                         "rows=%d proj_match=%d proj_diag=%g,%g,%g,%g\n",
                         static_cast<unsigned long long>(current.Sequence), p, static_cast<long long>(anchor),
                         static_cast<unsigned long long>(draw.VertexShader.StateKey),
                         static_cast<unsigned long long>(draw.FragmentShader.StateKey),
                         static_cast<unsigned>(draw.VertexCount), static_cast<int>(draw.Composition.Layer),
                         static_cast<int>(draw.State.OutputMerger.Blend.Enabled),
                         draw.State.OutputMerger.Stencil.Enabled ? 1 : 0,
                         draw.State.OutputMerger.Depth.WriteEnabled ? 1 : 0, particleBases != 0ULL ? 1 : 0,
                         tex[0], tex[1], tex[2], renderedTextures, used == &CarryCameraRowsLayout() ? 1 : 0,
                         projMatch, projDiag[0], projDiag[1], projDiag[2], projDiag[3]);
        }
    }
    std::stable_sort(carry.Inserts.begin(), carry.Inserts.end(),
                     [](const auto& a, const auto& b) { return a.AfterCurrent < b.AfterCurrent; });
}

// The view rows of `floats` moved by `motion` (applied on the left), then
// sampled at alpha between `fromMoved` (true: the moved rows are the alpha 0
// end) and the draw's own rows; the projection follows the measured one when
// the draw used the same projection.
void CarryVisualUniforms(const Fast::Renderer3ds::PicaVertexTransformLayout& layout, const VisualAffine& motion,
                         bool movedIsPrevious, const VisualProjectionRows& ownProjectionMatch,
                         const VisualProjectionRows& otherProjection, float alpha, VisualUniformFloats& floats) {
    const auto own = ReadAffine(floats, layout.ViewFirstUniform);
    const auto moved = MultiplyAffine(motion, own);
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) {
            const float ownValue = floats[layout.ViewFirstUniform + r][c];
            const float movedValue = static_cast<float>(moved[r][c]);
            floats[layout.ViewFirstUniform + r][c] = movedIsPrevious
                ? InterpolateFinite(movedValue, ownValue, alpha)
                : InterpolateFinite(ownValue, movedValue, alpha);
        }
    if (ReadProjection(layout, floats) != ownProjectionMatch) return;
    for (size_t r = 0; r < 4; ++r)
        for (size_t c = 0; c < 4; ++c) {
            const float ownValue = floats[layout.ProjectionFirstUniform + r][c];
            const float otherValue = otherProjection[r][c];
            floats[layout.ProjectionFirstUniform + r][c] = movedIsPrevious
                ? InterpolateFinite(otherValue, ownValue, alpha)
                : InterpolateFinite(ownValue, otherValue, alpha);
        }
}

void ResetVisualDrawView(Sm3dlPicaVisualDrawView& view, const Sm3dlPicaVulkanDrawPlan* plan) {
    view.BasePlan = plan;
    view.VertexUniforms.reset();
    view.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
    view.FragmentUniforms.reset();
    view.Viewport.reset();
    view.BlendConstantColor.reset();
    view.LightBinding.reset();
    view.HasVertexBindingOverrides = false;
}

// Applies the carry to a sample strictly between the endpoints.
void ApplyVisualUnmatchedCarry(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                               const VisualUnmatchedCarry& carry, float alpha,
                               Sm3dlPicaVisualFrameViewSample& output) {
    if (!carry.Camera || !(alpha > 0.0F && alpha < 1.0F)) return;
    size_t particleIdx = 0U;
    for (size_t c = 0; c < carry.CarryCurrent.size() && c < output.Draws.size(); ++c) {
        const uint8_t kind = carry.CarryCurrent[c];
        if (kind == 0U) continue;
        uint64_t particleBases = 0ULL;
        std::array<uint8_t, 4> particleProjPerm{0U, 1U, 2U, 3U};
        if (kind == 2U) {
            while (particleIdx < carry.ParticleCurrent.size() && carry.ParticleCurrent[particleIdx].Current < c) {
                ++particleIdx;
            }
            if (particleIdx < carry.ParticleCurrent.size() && carry.ParticleCurrent[particleIdx].Current == c) {
                particleBases = carry.ParticleCurrent[particleIdx].BasesMask;
                particleProjPerm = carry.ParticleCurrent[particleIdx].ProjectionPerm;
                ++particleIdx;
            }
        }
        auto& view = output.Draws[c];
        if (view.VertexUniforms) continue;  // an actor's carried palette won
        const auto& draw = current.Draws[c];
        view.VertexUniforms.emplace(draw.VertexShader.Uniforms);
        view.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
        if (kind == 2U) {
            CarryParticleUniforms(particleBases, particleProjPerm, carry.Forward, true, carry.ProjectionCurrent,
                                  carry.ProjectionPrevious, alpha, view.VertexUniforms->Floats);
        } else if (kind == 3U) {
            // View-space c3-c5 (View*Model) stencil shadow volume: left-multiply
            // c3-c5 by carry.Forward (V0*inv(V1)) and interpolate toward own
            // (V1*M1) so the shadow sits at View(alpha)*Model(1.0).
            auto& floats = view.VertexUniforms->Floats;
            const auto own = ReadAffine(floats, 3U);
            const auto moved = MultiplyAffine(carry.Forward, own);
            if (FiniteAffine(moved)) {
                for (size_t r = 0U; r < 3U; ++r) {
                    for (size_t cCol = 0U; cCol < 4U; ++cCol) {
                        floats[3U + r][cCol] =
                            InterpolateFinite(static_cast<float>(moved[r][cCol]),
                                              floats[3U + r][cCol], alpha);
                    }
                }
            }
            const auto& camLayout = CarryCameraRowsLayout();
            if (ReadsCameraRows(draw)) {
                CarryVisualUniforms(camLayout, carry.Forward, true, carry.ProjectionCurrent,
                                    carry.ProjectionPrevious, alpha, floats);
            } else if (ReadProjection(camLayout, floats) == carry.ProjectionCurrent) {
                for (size_t r = 0U; r < 4U; ++r) {
                    for (size_t cCol = 0U; cCol < 4U; ++cCol) {
                        floats[camLayout.ProjectionFirstUniform + r][cCol] =
                            InterpolateFinite(carry.ProjectionPrevious[r][cCol],
                                              floats[camLayout.ProjectionFirstUniform + r][cCol], alpha);
                    }
                }
            }
        } else {
            const auto& layout = *CarryLayoutUnpaired(draw);
            std::FILE* const dump = CarryDumpFile();
            const VisualAffine before =
                dump != nullptr ? ReadAffine(view.VertexUniforms->Floats, layout.ViewFirstUniform) : VisualAffine{};
            CarryVisualUniforms(layout, carry.Forward, true, carry.ProjectionCurrent,
                                carry.ProjectionPrevious, alpha, view.VertexUniforms->Floats);
            if (dump != nullptr) {
                const auto after = ReadAffine(view.VertexUniforms->Floats, layout.ViewFirstUniform);
                std::fprintf(dump, "  carried seq %llu cur=%zu vkey=%016llx vertices=%u alpha=%.3f own_t=(%g %g %g) after_t=(%g %g %g) own_r0=(%g %g %g)\n",
                             static_cast<unsigned long long>(current.Sequence), c,
                             static_cast<unsigned long long>(draw.VertexShader.StateKey),
                             static_cast<unsigned>(draw.VertexCount), alpha, before[0][3], before[1][3], before[2][3],
                             after[0][3], after[1][3], after[2][3], before[0][0], before[0][1], before[0][2]);
            }
        }
        ++output.InterpolatedDraws;
    }
    if (carry.Inserts.empty()) return;
    // Spread the current views to make room, from the back (swaps keep the
    // vertex-binding storage of every slot).
    const size_t count = output.Draws.size();
    output.Draws.resize(count + carry.Inserts.size());
    size_t write = output.Draws.size();
    size_t insert = carry.Inserts.size();
    for (size_t c = count; c-- > 0U;) {
        while (insert > 0U && carry.Inserts[insert - 1U].AfterCurrent == c) {
            const auto& entry = carry.Inserts[--insert];
            auto& view = output.Draws[--write];
            const auto& draw = previous.Draws[entry.Previous];
            ResetVisualDrawView(view, &draw);
            view.VertexUniforms.emplace(draw.VertexShader.Uniforms);
            view.VertexUniformNonZeroPageMask = 0x00FFFFFFU;
            if (entry.ParticleBases != 0ULL) {
                CarryParticleUniforms(entry.ParticleBases, entry.ProjectionPerm, carry.Backward, false,
                                      carry.ProjectionPrevious, carry.ProjectionCurrent, alpha,
                                      view.VertexUniforms->Floats);
            } else {
                CarryVisualUniforms(*CarryLayoutUnpaired(draw), carry.Backward, false, carry.ProjectionPrevious,
                                    carry.ProjectionCurrent, alpha, view.VertexUniforms->Floats);
            }
            ++output.InterpolatedDraws;
        }
        if (--write != c) std::swap(output.Draws[write], output.Draws[c]);
    }
}

} // namespace

struct Sm3dlPicaPreparedVisualTransition::Impl {
    VisualDrawMatching Matching;
    std::vector<VisualDrawDeltaFlags> DrawDeltas;
    Sm3dlPicaVisualTransitionStats Transition;
    uint64_t PreviousSequence = 0U;
    uint64_t CurrentSequence = 0U;
    size_t PreviousDrawCount = 0U;
    size_t CurrentDrawCount = 0U;
    bool Prepared = false;
    // Storage kept between frames: preparing a transition allocates nothing
    // once the capacities cover the scene.
    VisualMatchingScratch MatchingScratch;
    std::vector<double> TopTargetDeltas;
    // The factored palettes of this transition: alpha-independent, built by
    // the first sample strictly between the endpoints and shared by the rest.
    mutable VisualFactoredPaletteSet Palettes;
    mutable VisualPaletteScratch PaletteScratch;
    mutable VisualSampleMotionCache MotionCache;
    mutable bool PalettesReady = false;
    Sm3dlPicaVisualTransitionOptions Options;
    VisualUnmatchedCarry Carry;
    // Lead (config/fps60_lead = 1): the view rows of the frames of the last
    // two transitions, for LeadFactor. Not touched by Reset.
    uint64_t HistoryPreviousSequence = 0U;
    uint64_t HistoryCurrentSequence = 0U;
    std::optional<VisualViewRows> HistoryPreviousView;
    std::optional<VisualViewRows> HistoryCurrentView;
    // How far the in-between picture goes beyond the newer step, as a share
    // of half a step (LeadExtrapolationFactor).
    float LeadFactor = 1.0F;
    // Recent unmatched-current draw signatures (not touched by Reset; cleared
    // on non-consecutive sequence jumps) so toggling/blinking actors are never
    // re-inserted on their hidden 30 Hz steps during moving-camera interpolation.
    CarryBlinkHistory BlinkHistory;
    // Per-draw world-space motion history kept on the prepared transition (not
    // touched by Reset; cleared on non-consecutive sequence jumps) so
    // StepPrePrepare <-> Render handoffs never lose velocity continuity.
    PlaceMoveHistoryState MoveHistoryState;
};

Sm3dlPicaPreparedVisualTransition::Sm3dlPicaPreparedVisualTransition()
    : mImpl(std::make_unique<Impl>()) {
}

Sm3dlPicaPreparedVisualTransition::~Sm3dlPicaPreparedVisualTransition() =
    default;

Sm3dlPicaPreparedVisualTransition::Sm3dlPicaPreparedVisualTransition(
    Sm3dlPicaPreparedVisualTransition&&) noexcept = default;

Sm3dlPicaPreparedVisualTransition&
Sm3dlPicaPreparedVisualTransition::operator=(
    Sm3dlPicaPreparedVisualTransition&&) noexcept = default;

bool Sm3dlPicaPreparedVisualTransition::Prepare(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    Sm3dlPicaVisualInterpolationTiming* timing) {
    if (mImpl == nullptr) {
        mImpl = std::make_unique<Impl>();
    }
    Reset();
    VisualPreparedViews preparedViews;
    {
        // Lead: the camera of the frame before `previous` (from the last
        // transition, when it ended at `previous`) and of the two frames here.
        preparedViews.ResolveRows(previous, current);
        const auto& previousView = preparedViews.PreviousRows;
        const auto& currentView = preparedViews.CurrentRows;
        const bool consecutiveHistory =
            mImpl->HistoryCurrentSequence == previous.Sequence && mImpl->HistoryCurrentSequence != 0U;
        if (!consecutiveHistory) {
            mImpl->BlinkHistory.Clear();
            mImpl->MoveHistoryState.History.Sequence = ~0ULL;
        }
        const std::optional<VisualViewRows> beforeView =
            consecutiveHistory ? mImpl->HistoryPreviousView : std::nullopt;
        mImpl->LeadFactor = LeadExtrapolationFactor(beforeView, previousView, currentView);
        mImpl->HistoryPreviousSequence = previous.Sequence;
        mImpl->HistoryPreviousView = previousView;
        mImpl->HistoryCurrentSequence = current.Sequence;
        mImpl->HistoryCurrentView = currentView;
    }

#if defined(__SWITCH__)
    const uint64_t matchingStart = timing != nullptr ? armGetSystemTick() : 0U;
    BuildVisualDrawMatching(previous, current, mImpl->Matching, mImpl->MatchingScratch, &preparedViews,
                            &mImpl->MoveHistoryState);
    const uint64_t analysisStart = timing != nullptr ? armGetSystemTick() : 0U;
    mImpl->Transition = AnalyzeVisualTransitionWithMatching(
        previous, current, mImpl->Matching, &mImpl->DrawDeltas, &mImpl->TopTargetDeltas, &preparedViews,
        &mImpl->MoveHistoryState);
    if (timing != nullptr) {
        const uint64_t finished = armGetSystemTick();
        timing->MatchingNanoseconds += armTicksToNs(analysisStart - matchingStart);
        timing->AnalysisNanoseconds += armTicksToNs(finished - analysisStart);
    }
#else
    const auto matchingStart =
        timing != nullptr ? std::chrono::steady_clock::now()
                          : std::chrono::steady_clock::time_point{};
    BuildVisualDrawMatching(previous, current, mImpl->Matching, mImpl->MatchingScratch, &preparedViews,
                            &mImpl->MoveHistoryState);
    const auto analysisStart =
        timing != nullptr ? std::chrono::steady_clock::now()
                          : std::chrono::steady_clock::time_point{};
    mImpl->Transition = AnalyzeVisualTransitionWithMatching(
        previous, current, mImpl->Matching, &mImpl->DrawDeltas, &mImpl->TopTargetDeltas, &preparedViews,
        &mImpl->MoveHistoryState);
    if (timing != nullptr) {
        const auto finished = std::chrono::steady_clock::now();
        timing->MatchingNanoseconds += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                analysisStart - matchingStart)
                .count());
        timing->AnalysisNanoseconds += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                finished - analysisStart)
                .count());
    }
#endif

    // Desktop diagnostics: SM3DL_INTERP_UNMATCHED_DUMP=<file> lists, per pair
    // of game frames, the draws of the newer frame that found no partner
    // (drawn in the in-between picture without their own motion: they move
    // 30 times a second; owner, 2026-12-06: "sometimes a jittery 60").
    static std::FILE* const unmatchedDump = []() -> std::FILE* {
#if defined(__SWITCH__)
        if (std::FILE* cfg = std::fopen(
                StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_unmatched_dump").c_str(), "rb")) {
            const int first = std::fgetc(cfg);
            std::fclose(cfg);
            if (first == '1') {
                return std::fopen(
                    StarboardCtr::GetTitleIdentity().SwitchLogPath("interp_unmatched_dump.txt").c_str(), "w");
            }
        }
        return nullptr;
#else
        const char* path = std::getenv("SM3DL_INTERP_UNMATCHED_DUMP");
        return path != nullptr ? std::fopen(path, "w") : nullptr;
#endif
    }();
    if (unmatchedDump != nullptr) {
        size_t unmatched = 0;
        for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
            if (mImpl->Matching.PreviousByCurrent[currentIndex].has_value()) continue;
            ++unmatched;
            const auto& draw = current.Draws[currentIndex];
            const bool mova = draw.VertexShader.TemporalProgram && draw.VertexShader.TemporalProgram->UsesAddressRegister;
            // The camera carry's conditions (BuildVisualUnmatchedCarry): an unpaired draw is carried
            // with the camera only with a known transform layout, on a world layer, into the
            // upper picture; otherwise it moves 30 times a second (B48).
            const bool carryLayout = CarryLayout(draw) != nullptr;
            const bool carryWorld = CarryWorldLayer(draw);
            const bool carryTop = draw.State.Framebuffer.ColorPhysicalAddress == current.TopTransfer.InputPhysicalAddress;
            const bool carryRows = !carryLayout && ReadsCameraRows(draw);
            std::fprintf(unmatchedDump,
                         "unmatched %llu cur=%zu layer=%d vkey=%016llx fkey=%016llx vertices=%u blend=%d "
                         "mova=%d stencil=%d carry_layout=%d carry_world=%d carry_top=%d carry_rows=%d\n",
                         static_cast<unsigned long long>(current.Sequence), currentIndex,
                         static_cast<int>(draw.Composition.Layer),
                         static_cast<unsigned long long>(draw.VertexShader.StateKey),
                         static_cast<unsigned long long>(draw.FragmentShader.StateKey),
                         static_cast<unsigned>(draw.VertexCount),
                         static_cast<int>(draw.State.OutputMerger.Blend.Enabled),
                         mova ? 1 : 0, draw.State.OutputMerger.Stencil.Enabled ? 1 : 0,
                         carryLayout ? 1 : 0, carryWorld ? 1 : 0, carryTop ? 1 : 0, carryRows ? 1 : 0);
            if (!carryLayout && !carryRows && draw.VertexShader.TemporalProgram) {
                // The particle carry's conditions (CollectParticleMatrixBases, B48), one by one: which
                // of them an unpaired draw without camera rows fails.
                const auto& program = *draw.VertexShader.TemporalProgram;
                const DrawUniformReads reads = UniformReadsByDraw(draw);
                const uint64_t directOnly0 = reads.Direct[0] & ~reads.Indexed[0];
                constexpr uint64_t kCameraRowMaskHigh = ((uint64_t{1} << 7U) - 1ULL) << (0x56U - 64U);
                const uint64_t particleBases = CollectParticleMatrixBases(draw);
                const int particleReject = gParticleReject;
                const bool projMatch =
                    mImpl->Carry.Camera &&
                    MatchParticleSceneProjection(draw.VertexShader.Uniforms.Floats, mImpl->Carry.ProjectionCurrent)
                        .has_value();
                std::fprintf(unmatchedDump,
                             "  particles enabled=%d world_projection=%d c0_c3_direct=%d c32_c34_indexed=%d "
                             "camera_rows=%d c3_pattern=%d proj_match=%d vertices_ok=%d bases=%llx reject=%d direct0=%016llx "
                             "indexed0=%016llx vertex_reads0=%016llx\n",
                             CarryParticlesEnabled() && gNw4cViewMatrixUniforms.load(std::memory_order_relaxed) ? 1 : 0,
                             program.UsesWorldProjectionRows ? 1 : 0,
                             (directOnly0 & 0xFULL) == 0xFULL ? 1 : 0,
                             ((reads.Indexed[0] >> 32U) & 0x7ULL) == 0x7ULL ? 1 : 0,
                             (reads.Direct[1] & kCameraRowMaskHigh) != 0ULL ? 1 : 0,
                             IsPerspectiveParticleProjection(draw.VertexShader.Uniforms.Floats) ? 1 : 0,
                             projMatch ? 1 : 0,
                             draw.VertexCount != 0U && draw.VertexCount <= 1536U && !draw.VertexAttributes.empty() ? 1 : 0,
                             static_cast<unsigned long long>(particleBases), particleReject,
                             static_cast<unsigned long long>(reads.Direct[0]),
                             static_cast<unsigned long long>(reads.Indexed[0]),
                             static_cast<unsigned long long>((particleReject == 15 || particleReject == 18 || particleReject == 21) ? gParticleRejectReads : 0ULL));
                const auto& f = draw.VertexShader.Uniforms.Floats;
                std::fprintf(unmatchedDump, "  c0-c3 %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g\n",
                             f[0][0], f[0][1], f[0][2], f[0][3], f[1][0], f[1][1], f[1][2], f[1][3],
                             f[2][0], f[2][1], f[2][2], f[2][3], f[3][0], f[3][1], f[3][2], f[3][3]);
            }
            if (!carryLayout && draw.VertexShader.TemporalProgram) {
                // Which part of the transform layout is missing (the carry itself reads only the
                // view and projection rows).
                const auto& t = draw.VertexShader.TemporalProgram->Hooks.Transform;
                std::fprintf(unmatchedDump, "  layout op=%d proj=%d/%d view=%d/%d model=%d/%d pos=%d normal=%d\n",
                             static_cast<int>(t.Operation), t.ProjectionFirstUniform, t.ProjectionRowCount,
                             t.ViewFirstUniform, t.ViewRowCount, t.ModelFirstUniform, t.ModelRowCount,
                             t.PositionInputRegister, t.NormalInputRegister);
                // The float rows the program reads at this entry point (direct and through the
                // address register), to see where a program without the camera rows gets its camera.
                const auto rowList = [](const RowMask& mask) {
                    std::string text;
                    const auto has = [&](size_t row) { return ((mask[row / 64U] >> (row % 64U)) & 1U) != 0U; };
                    for (size_t row = 0; row < 96U; ++row) {
                        if (!has(row)) continue;
                        size_t end = row;
                        while (end + 1U < 96U && has(end + 1U)) ++end;
                        char part[32];
                        if (end == row) std::snprintf(part, sizeof(part), "%sc%zu", text.empty() ? "" : ",", row);
                        else std::snprintf(part, sizeof(part), "%sc%zu-c%zu", text.empty() ? "" : ",", row, end);
                        text += part;
                        row = end;
                    }
                    return text.empty() ? std::string("-") : text;
                };
                const DrawUniformReads reads = UniformReadsByDraw(draw);
                std::fprintf(unmatchedDump, "  rows world_projection=%d direct=%s indexed=%s\n",
                             draw.VertexShader.TemporalProgram->UsesWorldProjectionRows ? 1 : 0,
                             rowList(reads.Direct).c_str(), rowList(reads.Indexed).c_str());
                // A program without the camera rows: whether its rows c0-c3 hold the scene's
                // projection (c86-c89, left by the model draws) and c4-c6 its view (c90-c92).
                const auto& f = draw.VertexShader.Uniforms.Floats;
                if (!draw.VertexShader.TemporalProgram->UsesWorldProjectionRows && f.size() >= 0x5DU) {
                    const auto same = [&](size_t a, size_t b, size_t n) {
                        for (size_t i = 0; i < n; ++i)
                            if (std::memcmp(f[a + i].data(), f[b + i].data(), sizeof(f[a + i])) != 0) return false;
                        return true;
                    };
                    std::fprintf(unmatchedDump,
                                 "  cam c0-c3=c86-c89:%d c4-c6=c90-c92:%d c0=%g,%g,%g,%g c86=%g,%g,%g,%g "
                                 "c4=%g,%g,%g,%g c90=%g,%g,%g,%g\n",
                                 same(0U, 0x56U, 4U) ? 1 : 0, same(4U, 0x5AU, 3U) ? 1 : 0,
                                 f[0][0], f[0][1], f[0][2], f[0][3], f[0x56][0], f[0x56][1], f[0x56][2], f[0x56][3],
                                 f[4][0], f[4][1], f[4][2], f[4][3], f[0x5A][0], f[0x5A][1], f[0x5A][2], f[0x5A][3]);
                }
            }
            // Draws of the previous frame with the same programs and vertex
            // count: what differs (the reason the tiers found no partner).
            size_t candidates = 0, sameStructure = 0, sameStructureFree = 0, samePipelineFree = 0;
            const uint64_t structure = ComputeStructuralDrawIdentity(draw);
            const uint64_t pipeline = ComputePipelineDrawIdentity(draw);
            for (size_t p = 0; p < previous.Draws.size(); ++p) {
                const auto& other = previous.Draws[p];
                if (other.VertexShader.StateKey != draw.VertexShader.StateKey ||
                    other.FragmentShader.StateKey != draw.FragmentShader.StateKey ||
                    other.VertexCount != draw.VertexCount) {
                    continue;
                }
                bool taken = false;
                for (const auto& m : mImpl->Matching.PreviousByCurrent) {
                    if (m.has_value() && m->PreviousIndex == p) taken = true;
                }
                const bool sameS = ComputeStructuralDrawIdentity(other) == structure;
                sameStructure += sameS ? 1U : 0U;
                sameStructureFree += sameS && !taken ? 1U : 0U;
                samePipelineFree += !taken && ComputePipelineDrawIdentity(other) == pipeline ? 1U : 0U;
            }
            for (size_t p = 0; p < previous.Draws.size(); ++p) {
                const auto& other = previous.Draws[p];
                if (other.VertexShader.StateKey != draw.VertexShader.StateKey ||
                    other.FragmentShader.StateKey != draw.FragmentShader.StateKey ||
                    other.VertexCount != draw.VertexCount) {
                    continue;
                }
                if (candidates++ >= 2U) continue;
                bool matchedElsewhere = false;
                for (const auto& m : mImpl->Matching.PreviousByCurrent) {
                    if (m.has_value() && m->PreviousIndex == p) matchedElsewhere = true;
                }
                const auto indexA = other.ResolvedIndexBytes();
                const auto indexB = draw.ResolvedIndexBytes();
                std::fprintf(unmatchedDump,
                             "  prev=%zu taken=%d structural_equal=%d pipeline_equal=%d base_vertex=%u/%u "
                             "vertex_offset=%u/%u index_equal=%d bindings=%zu/%zu",
                             p, matchedElsewhere ? 1 : 0,
                             ComputeStructuralDrawIdentity(other) == ComputeStructuralDrawIdentity(draw) ? 1 : 0,
                             ComputePipelineDrawIdentity(other) == ComputePipelineDrawIdentity(draw) ? 1 : 0,
                             static_cast<unsigned>(other.BaseVertex), static_cast<unsigned>(draw.BaseVertex),
                             static_cast<unsigned>(other.State.VertexInput.VertexOffset),
                             static_cast<unsigned>(draw.State.VertexInput.VertexOffset),
                             indexA.size() == indexB.size() &&
                                     std::equal(indexA.begin(), indexA.end(), indexB.begin()) ? 1 : 0,
                             other.VertexBindings.size(), draw.VertexBindings.size());
                for (size_t b = 0; b < std::min(other.VertexBindings.size(), draw.VertexBindings.size()); ++b) {
                    std::fprintf(unmatchedDump, " size%zu=%zu/%zu", b, other.VertexBindings[b].ResolvedBytes().size(),
                                 draw.VertexBindings[b].ResolvedBytes().size());
                }
                for (size_t l = 0; l < std::min<size_t>(3U, other.State.VertexInput.Loaders.size()); ++l) {
                    std::fprintf(unmatchedDump, " loader%zu=%u/%u", l,
                                 static_cast<unsigned>(other.State.VertexInput.Loaders[l].DataOffset),
                                 static_cast<unsigned>(draw.State.VertexInput.Loaders[l].DataOffset));
                }
                std::fprintf(unmatchedDump, "\n");
            }
            std::fprintf(unmatchedDump, "  candidates=%zu same_structure=%zu same_structure_free=%zu "
                                        "same_pipeline_free=%zu\n",
                         candidates, sameStructure, sameStructureFree, samePipelineFree);
        }
        // camera/candidates: the unpaired-draw carry's camera measurement of the transition before.
        std::fprintf(unmatchedDump, "frame %llu draws=%zu unmatched=%zu previous_unmatched=%zu camera=%d candidates=%zu votes=%zu/%zu det=%g d00=%g\n",
                     static_cast<unsigned long long>(current.Sequence), current.Draws.size(), unmatched,
                     mImpl->Matching.UnmatchedPrevious, mImpl->Carry.Camera ? 1 : 0, mImpl->Carry.Candidates.size(),
                     gCarryVoteBest, gCarryVoters, gCarryDet, gCarryDelta0);
        if (mImpl->Carry.Camera) {
            const auto& p = mImpl->Carry.ProjectionCurrent;
            std::fprintf(unmatchedDump, "  donor_proj %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g\n",
                         p[0][0], p[0][1], p[0][2], p[0][3], p[1][0], p[1][1], p[1][2], p[1][3],
                         p[2][0], p[2][1], p[2][2], p[2][3], p[3][0], p[3][1], p[3][2], p[3][3]);
        }
        std::fflush(unmatchedDump);
    }

    // Desktop diagnostics: SM3DL_INTERP_MATCH_DUMP=<file> lists, per pair
    // of game frames, the paired draws whose vertex uniforms change by more
    // than 0.2 (normalized), with the row that changes most.
    static std::FILE* const matchDump = []() -> std::FILE* {
#if defined(__SWITCH__)
        if (std::FILE* cfg = std::fopen(
                StarboardCtr::GetTitleIdentity().SwitchConfigPath("interp_match_dump").c_str(), "rb")) {
            const int first = std::fgetc(cfg);
            std::fclose(cfg);
            if (first == '1') {
                return std::fopen(
                    StarboardCtr::GetTitleIdentity().SwitchLogPath("interp_match_dump.txt").c_str(), "w");
            }
        }
        return nullptr;
#else
        const char* path = std::getenv("SM3DL_INTERP_MATCH_DUMP");
        return path != nullptr ? std::fopen(path, "w") : nullptr;
#endif
    }();
    if (matchDump != nullptr) {
        for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
            const auto& match = mImpl->Matching.PreviousByCurrent[currentIndex];
            if (!match.has_value()) continue;
            const auto& before = previous.Draws[match->PreviousIndex];
            const auto& after = current.Draws[currentIndex];
            const double delta = NormalizedVertexUniformDelta(before, after);
            if (delta <= 0.2) continue;
            const auto& a = before.VertexShader.Uniforms.Floats;
            const auto& b = after.VertexShader.Uniforms.Floats;
            size_t worstRow = 0;
            double worst = -1.0;
            size_t rowsChanged = 0;
            for (size_t row = 0; row < a.size(); ++row) {
                if (!IsContinuousVertexUniform(row) || a[row] == b[row]) continue;
                ++rowsChanged;
                double rowDelta = 0.0;
                for (size_t c = 0; c < 4U; ++c) {
                    const double scale = std::max({1.0, std::abs(double(a[row][c])), std::abs(double(b[row][c]))});
                    rowDelta = std::max(rowDelta, std::abs(double(b[row][c]) - double(a[row][c])) / scale);
                }
                if (rowDelta > worst) {
                    worst = rowDelta;
                    worstRow = row;
                }
            }
            std::fprintf(matchDump,
                         "pair %llu %llu cur=%zu prev=%zu kind=%d delta=%.3f layer=%d vkey=%016llx fkey=%016llx "
                         "vertices=%u blend=%d rows=%zu worst_row=0x%zx a=(%g %g %g %g) b=(%g %g %g %g) blended=%d "
                         "program=%d transform=%d world_rows=%d skeleton=%d camera_only=%d view_rows=%d mova=%d words=%u main=%u attrs=%u stencil=%d\n",
                         static_cast<unsigned long long>(previous.Sequence),
                         static_cast<unsigned long long>(current.Sequence), currentIndex, match->PreviousIndex,
                         static_cast<int>(match->Kind), delta, static_cast<int>(after.Composition.Layer),
                         static_cast<unsigned long long>(after.VertexShader.StateKey),
                         static_cast<unsigned long long>(after.FragmentShader.StateKey),
                         static_cast<unsigned>(after.VertexCount),
                         static_cast<int>(after.State.OutputMerger.Blend.Enabled), rowsChanged, worstRow,
                         double(a[worstRow][0]), double(a[worstRow][1]), double(a[worstRow][2]), double(a[worstRow][3]),
                         double(b[worstRow][0]), double(b[worstRow][1]), double(b[worstRow][2]), double(b[worstRow][3]),
                         mImpl->DrawDeltas[currentIndex].VertexUniforms ? 1 : 0,
                         after.VertexShader.TemporalProgram ? 1 : 0,
                         after.VertexShader.TemporalProgram && after.VertexShader.TemporalProgram->Hooks.Transform.Available() ? 1 : 0,
                         after.VertexShader.TemporalProgram && after.VertexShader.TemporalProgram->UsesWorldProjectionRows ? 1 : 0,
                         after.VertexShader.TemporalProgram && after.VertexShader.TemporalProgram->Hooks.Skeleton.Available() ? 1 : 0,
                         mImpl->DrawDeltas[currentIndex].VertexUniformsCameraOnly ? 1 : 0,
                         after.VertexShader.TemporalProgram && after.VertexShader.TemporalProgram->UsesViewRows ? 1 : 0,
                         after.VertexShader.TemporalProgram && after.VertexShader.TemporalProgram->UsesAddressRegister ? 1 : 0,
                         after.VertexShader.TemporalProgram ? after.VertexShader.TemporalProgram->ReachableWords : 0U,
                         after.VertexShader.TemporalProgram ? after.VertexShader.TemporalProgram->MainOffset : 0U,
                         static_cast<unsigned>(after.State.VertexInput.AttributeCount),
                         after.State.OutputMerger.Stencil.Enabled ? 1 : 0);
            // The rows that changed (hex), and the last column (a matrix
            // row's translation) of the first twelve, before -> after.
            std::fprintf(matchDump, "  changed:");
            size_t listed = 0;
            for (size_t row = 0; row < a.size(); ++row) {
                if (!IsContinuousVertexUniform(row) || a[row] == b[row]) continue;
                if (listed++ < 12U) {
                    std::fprintf(matchDump, " %zx(%g->%g)", row, double(a[row][3]), double(b[row][3]));
                } else {
                    std::fprintf(matchDump, " %zx", row);
                }
            }
            std::fprintf(matchDump, "\n");
        }
        std::fflush(matchDump);
    }
    // Desktop diagnostics: SM3DL_INTERP_STENCIL_DUMP=<file> lists the
    // stencil draws of each pair of game frames with their pairing and rows.
    static std::FILE* const stencilDump = [] {
        const char* path = std::getenv("SM3DL_INTERP_STENCIL_DUMP");
        return path != nullptr ? std::fopen(path, "w") : nullptr;
    }();
    if (stencilDump != nullptr) {
        for (size_t currentIndex = 0; currentIndex < current.Draws.size(); ++currentIndex) {
            const auto& after = current.Draws[currentIndex];
            if (!after.State.OutputMerger.Stencil.Enabled) continue;
            const auto& match = mImpl->Matching.PreviousByCurrent[currentIndex];
            // same_vertices: the paired draws' vertex and index bytes are equal.
            int sameVertices = -1;
            if (match.has_value()) {
                const auto& before = previous.Draws[match->PreviousIndex];
                const auto equal = [](std::span<const uint8_t> x, std::span<const uint8_t> y) {
                    return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size()) == 0);
                };
                sameVertices = before.VertexBindings.size() == after.VertexBindings.size() &&
                               equal(before.ResolvedIndexBytes(), after.ResolvedIndexBytes());
                for (size_t binding = 0; sameVertices == 1 && binding < after.VertexBindings.size(); ++binding)
                    sameVertices = equal(before.VertexBindings[binding].ResolvedBytes(),
                                         after.VertexBindings[binding].ResolvedBytes());
            }
            std::fprintf(stencilDump, "seq %llu cur=%zu prev=%d kind=%d vertices=%u vkey=%016llx same_vertices=%d stencil=%d/%d/%d/%d depth=%d/%d\n",
                         static_cast<unsigned long long>(current.Sequence), currentIndex,
                         match.has_value() ? static_cast<int>(match->PreviousIndex) : -1,
                         match.has_value() ? static_cast<int>(match->Kind) : -1, static_cast<unsigned>(after.VertexCount),
                         static_cast<unsigned long long>(after.VertexShader.StateKey), sameVertices,
                         static_cast<int>(after.State.OutputMerger.Stencil.Compare),
                         static_cast<int>(after.State.OutputMerger.Stencil.Pass),
                         static_cast<int>(after.State.OutputMerger.Stencil.DepthFail),
                         static_cast<int>(after.State.OutputMerger.Stencil.Reference),
                         static_cast<int>(after.State.OutputMerger.Depth.Compare),
                         after.State.OutputMerger.Depth.WriteEnabled ? 1 : 0);
            const auto& b = after.VertexShader.Uniforms.Floats;
            for (size_t row = 0; row < b.size(); ++row) {
                if (match.has_value() && previous.Draws[match->PreviousIndex].VertexShader.Uniforms.Floats[row] == b[row]) continue;
                const auto* a = match.has_value() ? &previous.Draws[match->PreviousIndex].VertexShader.Uniforms.Floats[row] : nullptr;
                std::fprintf(stencilDump, "  r%02zx (%.3f %.3f %.3f %.3f) <- (%.3f %.3f %.3f %.3f)\n", row,
                             double(b[row][0]), double(b[row][1]), double(b[row][2]), double(b[row][3]),
                             a ? double((*a)[0]) : 0.0, a ? double((*a)[1]) : 0.0, a ? double((*a)[2]) : 0.0,
                             a ? double((*a)[3]) : 0.0);
            }
        }
        std::fprintf(stencilDump,
                     "place seq %llu groups=%llu order_kept=%llu pairs=%llu reordered=%llu unpaired=%llu us=%llu\n",
                     static_cast<unsigned long long>(current.Sequence),
                     static_cast<unsigned long long>(gPlacePairingStats.Groups),
                     static_cast<unsigned long long>(gPlacePairingStats.OrderKept),
                     static_cast<unsigned long long>(gPlacePairingStats.Pairs),
                     static_cast<unsigned long long>(gPlacePairingStats.Reordered),
                     static_cast<unsigned long long>(gPlacePairingStats.Unpaired),
                     static_cast<unsigned long long>(gPlacePairingStats.Nanoseconds / 1000U));
        std::fflush(stencilDump);
    }
    if (mImpl->Options.CarryUnmatched) {
        BuildVisualUnmatchedCarry(previous, current, mImpl->Matching, mImpl->Carry, &mImpl->BlinkHistory);
        std::vector<uint64_t>* appeared = nullptr;
        std::vector<uint64_t>* vanished = nullptr;
        mImpl->BlinkHistory.BeginStep(appeared, vanished);
        for (size_t c = 0; c < current.Draws.size(); ++c) {
            if (!mImpl->Matching.PreviousByCurrent[c].has_value()) {
                appeared->push_back(CarryBlinkSignature(current.Draws[c]));
            }
        }
        for (size_t p = 0; p < previous.Draws.size(); ++p) {
            if (p < mImpl->Carry.CurrentByPrevious.size() && mImpl->Carry.CurrentByPrevious[p] < 0) {
                vanished->push_back(CarryBlinkSignature(previous.Draws[p]));
            }
        }
        mImpl->BlinkHistory.FinishStep();
    }
    mImpl->PreviousSequence = previous.Sequence;
    mImpl->CurrentSequence = current.Sequence;
    mImpl->PreviousDrawCount = previous.Draws.size();
    mImpl->CurrentDrawCount = current.Draws.size();
    mImpl->Prepared = !current.Draws.empty();
    return mImpl->Prepared;
}

Sm3dlPicaPreparedVisualTransition::WholeFrame Sm3dlPicaPreparedVisualTransition::PlanSample(
    float& alpha) const noexcept {
    const int leadMode = LeadMode();
    if (leadMode == 2) {
        // Lead: the step picture is the newer step itself, the in-between
        // picture lies beyond it (alpha 1 + alpha), by less while the camera
        // slows down (LeadFactor).
        if (alpha <= 0.0F) return WholeFrame::Current;
        if (alpha < 1.0F) alpha = std::min(1.0F + alpha * mImpl->LeadFactor, kMaxSampleAlpha);
        if (alpha <= 1.0F) return WholeFrame::Current;
    } else if (leadMode == 1) {
        // Half lead: half a step later; the newer step at alpha 1 exactly.
        alpha += 0.5F;
        if (alpha >= 1.0F) return WholeFrame::Current;
    }
    if (mImpl->Options.ExactStep && alpha <= 0.0F) {
        // The step frame: the previous guest frame as the game drew it.
        return WholeFrame::Previous;
    }
    return WholeFrame::None;
}

bool Sm3dlPicaPreparedVisualTransition::SampleViewsWholeFrame(float alpha) const noexcept {
    return mImpl != nullptr && PlanSample(alpha) != WholeFrame::None;
}

bool Sm3dlPicaPreparedVisualTransition::Sample(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current, float alpha,
    Sm3dlPicaVisualFrameViewSample& output,
    Sm3dlPicaVisualInterpolationTiming* timing) const {
    if (!Ready() || previous.Sequence != mImpl->PreviousSequence ||
        current.Sequence != mImpl->CurrentSequence ||
        previous.Draws.size() != mImpl->PreviousDrawCount ||
        current.Draws.size() != mImpl->CurrentDrawCount) {
        return false;
    }

    switch (PlanSample(alpha)) {
    case WholeFrame::Current:
        return ViewSm3dlPicaVisualFrame(current, output);
    case WholeFrame::Previous:
        return ViewSm3dlPicaVisualFrame(previous, output);
    case WholeFrame::None:
        break;
    }
#if defined(__SWITCH__)
    const uint64_t samplingStart = timing != nullptr ? armGetSystemTick() : 0U;
#else
    const auto samplingStart =
        timing != nullptr ? std::chrono::steady_clock::now()
                          : std::chrono::steady_clock::time_point{};
#endif
    if (alpha > 0.0F && alpha < 1.0F && !mImpl->PalettesReady) {
        ShareVisualPaletteMotions(previous, current, mImpl->Matching.PreviousByCurrent, mImpl->Palettes,
                                  mImpl->PaletteScratch);
        mImpl->PalettesReady = true;
    }
    const bool sampled = SampleVisualFrameViewWithMatching(
        previous, current, alpha, mImpl->Matching, output,
        mImpl->DrawDeltas, &mImpl->Palettes, &mImpl->MotionCache);
    if (sampled && mImpl->Options.CarryUnmatched) {
        ApplyVisualUnmatchedCarry(previous, current, mImpl->Carry, alpha, output);
    }
    if (timing != nullptr) {
#if defined(__SWITCH__)
        timing->SamplingNanoseconds +=
            armTicksToNs(armGetSystemTick() - samplingStart);
#else
        const auto finished = std::chrono::steady_clock::now();
        timing->SamplingNanoseconds += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                finished - samplingStart)
                .count());
#endif
    }
    return sampled;
}

void Sm3dlPicaPreparedVisualTransition::Reset() noexcept {
    if (mImpl == nullptr) {
        return;
    }
    // Cleared, not freed: the next transition reuses the storage.
    mImpl->Matching.PreviousByCurrent.clear();
    mImpl->Matching.StrictUniqueMatches = 0;
    mImpl->Matching.StrictOrdinalMatches = 0;
    mImpl->Matching.StructuralOrdinalMatches = 0;
    mImpl->Matching.PipelineOrdinalMatches = 0;
    mImpl->Matching.AmbiguousPrevious = 0;
    mImpl->Matching.AmbiguousCurrent = 0;
    mImpl->Matching.UnmatchedPrevious = 0;
    mImpl->Matching.UnmatchedCurrent = 0;
    mImpl->DrawDeltas.clear();
    mImpl->PalettesReady = false;
    mImpl->Carry.Clear();
    mImpl->Transition = {};
    mImpl->PreviousSequence = 0U;
    mImpl->CurrentSequence = 0U;
    mImpl->PreviousDrawCount = 0U;
    mImpl->CurrentDrawCount = 0U;
    mImpl->Prepared = false;
}

void Sm3dlPicaPreparedVisualTransition::SyncTemporalHistoryFrom(
    const Sm3dlPicaPreparedVisualTransition& other) {
    if (this == &other || other.mImpl == nullptr) {
        return;
    }
    if (mImpl == nullptr) {
        mImpl = std::make_unique<Impl>();
    }
    mImpl->HistoryPreviousSequence = other.mImpl->HistoryPreviousSequence;
    mImpl->HistoryCurrentSequence = other.mImpl->HistoryCurrentSequence;
    mImpl->HistoryPreviousView = other.mImpl->HistoryPreviousView;
    mImpl->HistoryCurrentView = other.mImpl->HistoryCurrentView;
    mImpl->BlinkHistory = other.mImpl->BlinkHistory;
    mImpl->MoveHistoryState.History = other.mImpl->MoveHistoryState.History;
    mImpl->MoveHistoryState.BuildingPrepared = false;
}

void Sm3dlPicaPreparedVisualTransition::SetOptions(
    const Sm3dlPicaVisualTransitionOptions& options) noexcept {
    if (mImpl == nullptr) mImpl = std::make_unique<Impl>();
    mImpl->Options = options;
}

Sm3dlPicaVisualTransitionOptions
Sm3dlPicaPreparedVisualTransition::Options() const noexcept {
    return mImpl != nullptr ? mImpl->Options : Sm3dlPicaVisualTransitionOptions{};
}

const Sm3dlPicaVisualUnmatchedStats&
Sm3dlPicaPreparedVisualTransition::UnmatchedStats() const noexcept {
    static const Sm3dlPicaVisualUnmatchedStats none;
    return mImpl != nullptr ? mImpl->Carry.Stats : none;
}

bool Sm3dlPicaPreparedVisualTransition::Ready() const noexcept {
    return mImpl != nullptr && mImpl->Prepared;
}

const Sm3dlPicaVisualTransitionStats&
Sm3dlPicaPreparedVisualTransition::Stats() const noexcept {
    static const Sm3dlPicaVisualTransitionStats unavailable;
    return mImpl != nullptr ? mImpl->Transition : unavailable;
}

int64_t Sm3dlPicaPreparedVisualTransition::PreviousIndexOf(
    size_t currentIndex, uint8_t* kind) const noexcept {
    if (mImpl == nullptr || !mImpl->Prepared ||
        currentIndex >= mImpl->Matching.PreviousByCurrent.size()) {
        return -1;
    }
    const auto& match = mImpl->Matching.PreviousByCurrent[currentIndex];
    if (!match) return -1;
    if (kind != nullptr) *kind = static_cast<uint8_t>(match->Kind);
    return static_cast<int64_t>(match->PreviousIndex);
}

Sm3dlPicaVulkanDrawOverrides Sm3dlPicaVisualDrawView::Overrides() const {
    Sm3dlPicaVulkanDrawOverrides overrides;
    overrides.VertexUniforms = VertexUniforms.has_value() ? &*VertexUniforms : nullptr;
    overrides.FragmentUniforms = FragmentUniforms.has_value() ? &*FragmentUniforms : nullptr;
    overrides.Viewport = Viewport.has_value() ? &*Viewport : nullptr;
    overrides.BlendConstantColor = BlendConstantColor.has_value() ? &*BlendConstantColor : nullptr;
    overrides.LightBinding = LightBinding.has_value() ? &*LightBinding : nullptr;
    overrides.VertexBindings = HasVertexBindingOverrides ? &VertexBindings : nullptr;
    return overrides;
}

uint64_t ComputeSm3dlPicaVisualDrawIdentityFromSplit(
    Sm3dlPicaCompositionDomain compositionDomain,
    const Sm3dlPicaCompositionAttribution& comp,
    const Sm3dlPicaDecodedDrawState& state,
    const Sm3dlPicaVulkanDrawPlan& plan) {
    uint64_t hash = kFnvOffset;
    HashValue(hash, compositionDomain);
    const auto& temporal = comp.TemporalIdentity;
    HashValue(hash, comp.Layer);
    HashValue(hash, comp.Provenance);
    if ((comp.SourcePc | comp.NativeValue) == 0U &&
        !comp.NativeProjectedShadow && !comp.NativeActorGeometry &&
        !comp.IsolatedLighting &&
        (comp.NativeActorIdentity | temporal.Owner | temporal.Instance |
         temporal.Part | temporal.Slot | temporal.Lifetime) == 0U) {
        constexpr size_t kEmptyCompTailBytes =
            sizeof(comp.SourcePc) + sizeof(comp.NativeValue) +
            sizeof(comp.NativeProjectedShadow) + sizeof(comp.NativeActorGeometry) +
            sizeof(comp.NativeActorIdentity) + sizeof(temporal.Owner) +
            sizeof(temporal.Instance) + sizeof(temporal.Part) +
            sizeof(temporal.Slot) + sizeof(temporal.Lifetime) +
            sizeof(comp.IsolatedLighting);
        hash *= FnvPrimePow(kEmptyCompTailBytes);
    } else {
        HashValue(hash, comp.SourcePc);
        HashValue(hash, comp.NativeValue);
        HashValue(hash, comp.NativeProjectedShadow);
        HashValue(hash, comp.NativeActorGeometry);
        HashValue(hash, comp.NativeActorIdentity);
        if ((temporal.Owner | temporal.Instance | temporal.Part |
             temporal.Slot | temporal.Lifetime) == 0U) {
            constexpr size_t kEmptyTemporalBytes =
                sizeof(temporal.Owner) + sizeof(temporal.Instance) +
                sizeof(temporal.Part) + sizeof(temporal.Slot) +
                sizeof(temporal.Lifetime);
            hash *= FnvPrimePow(kEmptyTemporalBytes);
        } else {
            HashValue(hash, temporal.Owner);
            HashValue(hash, temporal.Instance);
            HashValue(hash, temporal.Part);
            HashValue(hash, temporal.Slot);
            HashValue(hash, temporal.Lifetime);
        }
        HashValue(hash, comp.IsolatedLighting);
    }
    HashValue(hash, plan.VertexShader.StateKey);
    HashValue(hash, plan.FragmentShader.StateKey);
    HashValue(hash, plan.Indexed);
    HashValue(hash, plan.IndicesAre16Bit);
    HashValue(hash, plan.VertexCount);
    HashValue(hash, state.VertexInput.PhysicalBaseAddress);
    HashValue(hash, state.VertexInput.IndexPhysicalAddress);
    HashValue(hash, state.VertexInput.VertexOffset);
    static_assert(offsetof(Sm3dlPicaVertexLoaderState, DataOffset) == 0U &&
                  offsetof(Sm3dlPicaVertexLoaderState, PhysicalAddress) == 4U &&
                  offsetof(Sm3dlPicaVertexLoaderState, ByteStride) == 8U &&
                  offsetof(Sm3dlPicaVertexLoaderState, ComponentCount) == 9U &&
                  offsetof(Sm3dlPicaVertexLoaderState, Components) == 10U);
    const uint32_t activeLoaderMask =
        (&state == &plan.State && plan.DeferredMetaValid.Value)
            ? static_cast<uint32_t>(plan.NonZeroLoaderMask)
            : 0x0FFFU;
    size_t prevIndex = 0;
    for (uint32_t bits = activeLoaderMask; bits != 0U; bits &= bits - 1U) {
        const size_t index = static_cast<size_t>(std::countr_zero(bits));
        const auto& loader = state.VertexInput.Loaders[index];
        uint64_t w0 = 0U;
        uint64_t w1 = 0U;
        uint64_t w2 = 0U;
        std::memcpy(&w0, &loader.DataOffset, 8U);
        std::memcpy(&w1, &loader.ByteStride, 8U);
        std::memcpy(&w2, loader.Components.data() + 4U, 8U);
        if ((w0 | w1 | w2) == 0U) {
            continue;
        }
        const size_t zeroRun = index - prevIndex;
        if (zeroRun != 0U) {
            hash *= kFnvPrimePow22[zeroRun];
        }
        prevIndex = index + 1U;
        HashValue(hash, loader.PhysicalAddress);
        HashValue(hash, loader.DataOffset);
        HashValue(hash, loader.ByteStride);
        HashValue(hash, loader.ComponentCount);
        if constexpr (std::endian::native == std::endian::little) {
            uint64_t compLo = 0;
            uint32_t compHi = 0;
            std::memcpy(&compLo, loader.Components.data(), 8U);
            std::memcpy(&compHi, loader.Components.data() + 8U, 4U);
            if (compLo == 0U && compHi == 0U) {
                hash *= FnvPrimePow(12U);
            } else {
                HashValue(hash, compLo);
                if (compHi == 0U) {
                    hash *= FnvPrimePow(4U);
                } else {
                    HashValue(hash, compHi);
                }
            }
        } else {
            for (const uint8_t component : loader.Components) {
                HashValue(hash, component);
            }
        }
    }
    if (prevIndex < 12U) {
        hash *= kFnvPrimePow22[12U - prevIndex];
    }
    for (const auto& texture : plan.Textures) {
        HashValue(hash, texture.Slot);
        HashValue(hash, texture.State.PhysicalAddress);
        HashValue(hash, texture.State.Width);
        HashValue(hash, texture.State.Height);
        HashValue(hash, texture.State.Format);
        HashValue(hash, texture.State.Type);
    }
    HashValue(hash, state.Framebuffer.Width);
    HashValue(hash, state.Framebuffer.Height);
    HashValue(hash, state.Framebuffer.ColorFormat);
    HashValue(hash, state.Framebuffer.DepthFormat);
    HashValue(hash, state.Topology);
    return hash;
}

uint64_t
ComputeSm3dlPicaVisualDrawIdentity(const Sm3dlPicaVulkanDrawPlan& plan) {
    return ComputeSm3dlPicaVisualDrawIdentityFromSplit(
        plan.CompositionDomain, plan.Composition, plan.State, plan);
}

bool AreSm3dlPicaVisualDrawsCompatible(const Sm3dlPicaVulkanDrawPlan& previous,
                                       const Sm3dlPicaVulkanDrawPlan& current) {
    return HaveMatchingPipelineLayout(previous, current);
}

bool InterpolateSm3dlPicaVisualDraw(const Sm3dlPicaVulkanDrawPlan& previous,
                                    const Sm3dlPicaVulkanDrawPlan& current,
                                    float alpha,
                                    Sm3dlPicaVulkanDrawPlan& output) {
    if (!AreSm3dlPicaVisualDrawsCompatible(previous, current)) {
        return false;
    }
    VisualSceneLightInterpolation scenePoints;
    InterpolateCompatibleVisualDraw(previous, current, alpha, output, scenePoints);
    return true;
}

Sm3dlPicaVisualTransitionStats
AnalyzeSm3dlPicaVisualTransition(const Sm3dlPicaVisualFrame& previous,
                                 const Sm3dlPicaVisualFrame& current) {
    const auto matching = BuildVisualDrawMatching(previous, current);
    return AnalyzeVisualTransitionWithMatching(previous, current, matching);
}

bool MeasureSm3dlPicaVisualPairMoveForTest(
    const Sm3dlPicaVisualFrame& previous,
    const Sm3dlPicaVisualFrame& current,
    size_t previousDrawIndex,
    size_t currentDrawIndex,
    float* outCost,
    float* outTranslationDistance) {
    if (previousDrawIndex >= previous.Draws.size() ||
        currentDrawIndex >= current.Draws.size()) {
        return false;
    }
    VisualPreparedViews views;
    if (!views.ResolvePlace(previous, current)) {
        return false;
    }
    const PlaceMove move = MeasurePairMove(
        previous.Draws[previousDrawIndex],
        current.Draws[currentDrawIndex],
        views.PreviousPlace,
        views.CurrentPlace);
    if (!move.Known) {
        return false;
    }
    if (outCost != nullptr) *outCost = move.Cost;
    if (outTranslationDistance != nullptr) *outTranslationDistance = move.TranslationDistance;
    return true;
}

bool SampleSm3dlPicaVisualFrame(const Sm3dlPicaVisualFrame& previous,
                                const Sm3dlPicaVisualFrame& current,
                                float alpha,
                                Sm3dlPicaVisualFrameSample& output) {
    const auto matching = BuildVisualDrawMatching(previous, current);
    return SampleVisualFrameWithMatching(previous, current, alpha, matching, output);
}

bool AnalyzeAndSampleSm3dlPicaVisualFrame(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                          float alpha, Sm3dlPicaVisualTransitionStats& stats,
                                          Sm3dlPicaVisualFrameSample& output) {
    const auto matching = BuildVisualDrawMatching(previous, current);
    std::vector<VisualDrawDeltaFlags> drawDeltas;
    stats = AnalyzeVisualTransitionWithMatching(previous, current, matching, &drawDeltas);
    return SampleVisualFrameWithMatching(previous, current, alpha, matching, output, &drawDeltas);
}

bool AnalyzeAndSampleSm3dlPicaVisualFrameView(const Sm3dlPicaVisualFrame& previous, const Sm3dlPicaVisualFrame& current,
                                              float alpha, Sm3dlPicaVisualTransitionStats& stats,
                                              Sm3dlPicaVisualFrameViewSample& output,
                                              Sm3dlPicaVisualInterpolationTiming* timing) {
    thread_local std::vector<VisualDrawDeltaFlags> drawDeltas;
    drawDeltas.clear();
    if (timing == nullptr) {
        const auto matching = BuildVisualDrawMatching(previous, current);
        stats = AnalyzeVisualTransitionWithMatching(previous, current, matching, &drawDeltas);
        return SampleVisualFrameViewWithMatching(
            previous, current, alpha, matching, output, drawDeltas);
    }
#if defined(__SWITCH__)
    const uint64_t matchingStart = armGetSystemTick();
    const auto matching = BuildVisualDrawMatching(previous, current);
    const uint64_t analysisStart = armGetSystemTick();
    stats = AnalyzeVisualTransitionWithMatching(previous, current, matching, &drawDeltas);
    const uint64_t samplingStart = armGetSystemTick();
    const bool sampled = SampleVisualFrameViewWithMatching(
        previous, current, alpha, matching, output, drawDeltas);
    const uint64_t finished = armGetSystemTick();
    timing->MatchingNanoseconds += armTicksToNs(analysisStart - matchingStart);
    timing->AnalysisNanoseconds += armTicksToNs(samplingStart - analysisStart);
    timing->SamplingNanoseconds += armTicksToNs(finished - samplingStart);
    return sampled;
#else
    const auto matchingStart = std::chrono::steady_clock::now();
    const auto matching = BuildVisualDrawMatching(previous, current);
    const auto analysisStart = std::chrono::steady_clock::now();
    stats = AnalyzeVisualTransitionWithMatching(previous, current, matching, &drawDeltas);
    const auto samplingStart = std::chrono::steady_clock::now();
    const bool sampled = SampleVisualFrameViewWithMatching(
        previous, current, alpha, matching, output, drawDeltas);
    const auto finished = std::chrono::steady_clock::now();
    timing->MatchingNanoseconds += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            analysisStart - matchingStart)
            .count());
    timing->AnalysisNanoseconds += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            samplingStart - analysisStart)
            .count());
    timing->SamplingNanoseconds += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            finished - samplingStart)
            .count());
    return sampled;
#endif
}

// Effective state of the B48 carry switches (overrides included), for the perf log.
bool Sm3dlPicaVisualCarryCameraRowsEnabled() {
    return CarryCameraRowsEnabled();
}

bool Sm3dlPicaVisualCarryRowsProjectionEnabled() {
    return CarryRowsProjectionConfigured();
}

bool Sm3dlPicaVisualCarryParticlesEnabled() {
    return CarryParticlesEnabled();
}

} // namespace Sm3dlNativeGame
