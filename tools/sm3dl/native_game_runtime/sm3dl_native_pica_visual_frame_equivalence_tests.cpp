// Equivalence and cost of the render-thread visual-frame preparation (the
// fps60 path that runs before the first draw of every host frame): the draw
// matching between the latest and the new guest frame, the transition
// analysis and the interpolated samples, against a frozen copy of the code it
// replaced (sm3dl_native_pica_visual_frame_reference.inc).
//
//   [scale]        equivalence (scale 0: quick run for the sanitizers): thousands of random frames (scenes of 1-420
//                  draws with actors, skinned palettes, repeated draws,
//                  ambiguous groups, swapped pieces, reorders, insertions and
//                  deletions); every pair, every transition statistic and
//                  every sampled view (uniforms bit for bit, viewport, blend,
//                  light binding, vertex bytes) must be identical.
//   --threads      the same on 4 threads at once, each sampling every
//                  transition on another thread than the one that prepared
//                  it (as the render thread may sample what was prepared
//                  earlier): for TSan, no hidden shared or static state.
//   --bench [N]    cost per guest frame (Prepare + samples at 0 and 1/2, as
//                  the fps60 step and in-between frames do) for scenes of 200
//                  and 400 draws, reference vs. current.
//
//   --prepare-bench [R]  the live code alone with the shipped defaults (weak
//                  pairs, final pairing, carry, rigid blend, exact step) on a
//                  fixed scene of ~200 draws, read as the first title profile
//                  and as the generic one (camera rows c86-c92): a digest of
//                  every pair, statistic and sampled view (equal for two
//                  transitions fed the same frames; "--expect <hex> <hex>"
//                  compares it with a digest printed by another build), then
//                  the cost per guest frame of matching, analysis and the
//                  in-between sample, with the caches warm and after the plans
//                  were pushed out of them (as on the console, where a frame's
//                  plans are several MiB written by another core).
//
// Run it under ASan and TSan too (the prepared transition owns scratch that
// is reused between frames).
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_visual_frame_reference.inc"
#include "sm3dl_native_pica_affine_layout.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "starboard_title_hooks.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <future>
#include <thread>

namespace {

using namespace Sm3dlNativeGame;
namespace Ref = Sm3dlNativeGame::VisualFrameReference;

[[noreturn]] void Fail(const std::string& message) {
    std::fprintf(stderr, "sm3dl_native_pica_visual_frame_equivalence_tests: %s\n", message.c_str());
    std::exit(1);
}

void Require(bool condition, const std::string& message) {
    if (!condition) Fail(message);
}

constexpr uint32_t kTopColor = 0x18000000U;
constexpr uint32_t kShadowColor = 0x18400000U;

using Rows = std::array<std::array<float, 4>, 3>;

Rows Rotation(float angle, float x, float y, float z, int axis = 2) {
    const float c = std::cos(angle), s = std::sin(angle);
    Rows rows{};
    if (axis == 2) rows = {{{c, -s, 0, x}, {s, c, 0, y}, {0, 0, 1, z}}};
    else if (axis == 1) rows = {{{c, 0, s, x}, {0, 1, 0, y}, {-s, 0, c, z}}};
    else rows = {{{1, 0, 0, x}, {0, c, -s, y}, {0, s, c, z}}};
    return rows;
}

void Put(Sm3dlPicaVulkanDrawPlan& plan, size_t first, const Rows& rows) {
    for (size_t i = 0; i < 3; ++i) plan.VertexShader.Uniforms.Floats[first + i] = rows[i];
}

struct Rng {
    std::mt19937_64 Engine;
    explicit Rng(uint64_t seed) : Engine(seed) {}
    uint64_t Below(uint64_t n) { return n == 0 ? 0 : Engine() % n; }
    bool Chance(double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(Engine) < p; }
    float Real(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(Engine); }
};

using Bytes = std::shared_ptr<const std::vector<uint8_t>>;

// A persistent scene: room geometry, actors drawn in skinned pieces,
// repeated particle draws, CPU-animated meshes, light snapshots. Every
// guest frame is produced from it with smooth motion, like the game.
struct Scene {
    struct Room {
        uint64_t VertexKey = 0, FragmentKey = 0;
        size_t Vertices = 0, Indices = 0, Texture = 0;
        uint32_t VertexCount = 0;
        float Phase = 0;
        bool Cmb = false;
        bool Lit = false;
        bool Offscreen = false;
        bool Versioned = false;
    };
    struct Piece {
        size_t Bones = 0;          // shared bone-index buffer
        size_t Vertices = 0, Indices = 0;
        uint32_t VertexCount = 0;
        uint8_t Influences = 1;
        uint64_t Part = 0, Slot = 0, VertexKey = 0;
    };
    struct Actor {
        uint64_t Owner = 0, Instance = 0, Lifetime = 1;
        bool Native = true;
        float X = 0, Y = 0, Heading = 0, Speed = 0;
        std::vector<Piece> Pieces;
        size_t Variant = 0;        // a swapped piece (open/closed hand)
    };
    struct Particles {
        uint64_t VertexKey = 0;
        size_t Count = 0;
        size_t Vertices = 0;
        bool PerInstance = false;
    };

    std::vector<Bytes> VertexBuffers, IndexBuffers, BoneBuffers, Textures;
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> CmbProgram, PlainProgram;
    std::vector<Room> Rooms;
    std::vector<Actor> Actors;
    std::vector<Particles> Emitters;
    size_t AnimatedMeshes = 0;
    uint64_t Frame = 0;
    float Camera = 0;
    uint64_t NextSubmission = 1;
    uint64_t NextLifetime = 2;
    // The generic profile: the programs read the projection rows c86-c89 and
    // the view rows c90-c92, which every draw of the 3D scene then carries.
    bool CameraRows = false;

    Scene(Rng& rng, size_t targetDraws, bool cameraRows = false) : CameraRows(cameraRows) {
        auto cmb = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        cmb->AffineLayout = kSm3dlCmbAffineLayout;
        cmb->CmbTextureCoordinates = {true, true, true};
        CmbProgram = cmb;
        auto plain = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        cmb->UsesWorldProjectionRows = cameraRows;
        plain->UsesWorldProjectionRows = cameraRows;
        PlainProgram = plain;
        for (size_t i = 0; i < 48; ++i) {
            const size_t vertices = 64 + rng.Below(600);
            std::vector<uint8_t> bytes(vertices * 32U);
            for (auto& b : bytes) b = static_cast<uint8_t>(rng.Below(256));
            VertexBuffers.push_back(std::make_shared<const std::vector<uint8_t>>(std::move(bytes)));
            std::vector<uint8_t> indices((64 + rng.Below(1400)) * 2U);
            for (size_t k = 0; k < indices.size(); k += 2) {
                const auto v = static_cast<uint16_t>(rng.Below(vertices));
                indices[k] = static_cast<uint8_t>(v);
                indices[k + 1] = static_cast<uint8_t>(v >> 8);
            }
            IndexBuffers.push_back(std::make_shared<const std::vector<uint8_t>>(std::move(indices)));
            Textures.push_back(std::make_shared<const std::vector<uint8_t>>(64U, static_cast<uint8_t>(i)));
        }
        for (size_t i = 0; i < 24; ++i) {
            // Bone indices of a skinned piece: up to 4 influences per vertex,
            // within the 10-matrix palette (some pieces use only a few bones).
            const size_t span = 2 + rng.Below(9);
            const size_t base = rng.Below(10 - std::min<size_t>(span, 9));
            std::vector<uint8_t> bones(700U * 4U);
            for (auto& b : bones) b = static_cast<uint8_t>(base + rng.Below(span));
            BoneBuffers.push_back(std::make_shared<const std::vector<uint8_t>>(std::move(bones)));
        }
        const size_t actorDraws = targetDraws * 3 / 10;
        const size_t particleDraws = targetDraws / 6;
        AnimatedMeshes = std::max<size_t>(1, targetDraws / 60);
        const size_t roomDraws = targetDraws > actorDraws + particleDraws + AnimatedMeshes
                                     ? targetDraws - actorDraws - particleDraws - AnimatedMeshes
                                     : 1;
        for (size_t i = 0; i < roomDraws; ++i) {
            Room room;
            // Repeated meshes (same keys, buffers): equal strict identities.
            const bool repeat = !Rooms.empty() && rng.Chance(0.15);
            if (repeat) room = Rooms[rng.Below(Rooms.size())];
            else {
                room.VertexKey = 1 + rng.Below(6);
                room.FragmentKey = 100 + rng.Below(14);
                room.Vertices = rng.Below(VertexBuffers.size());
                room.Indices = rng.Below(IndexBuffers.size());
                room.Texture = rng.Below(Textures.size());
                room.VertexCount = static_cast<uint32_t>(IndexBuffers[room.Indices]->size() / 2U);
                room.Cmb = rng.Chance(0.7);
                room.Lit = rng.Chance(0.2);
                room.Offscreen = rng.Chance(0.05);
                room.Versioned = rng.Chance(0.5);
            }
            room.Phase = rng.Real(0, 6.28F);
            Rooms.push_back(room);
        }
        size_t made = 0;
        uint64_t owner = 0x1000;
        while (made < actorDraws) {
            Actor actor;
            actor.Owner = owner++;
            actor.Instance = actor.Owner * 3;
            actor.Native = rng.Chance(0.85);
            actor.X = rng.Real(-300, 300);
            actor.Y = rng.Real(-300, 300);
            actor.Heading = rng.Real(0, 6.28F);
            actor.Speed = rng.Real(0, 3);
            const size_t pieces = 1 + rng.Below(8);
            for (size_t p = 0; p < pieces; ++p) {
                Piece piece;
                piece.Bones = rng.Below(BoneBuffers.size());
                piece.Vertices = rng.Below(VertexBuffers.size());
                piece.Indices = rng.Below(IndexBuffers.size());
                piece.VertexCount = static_cast<uint32_t>(
                    std::min<size_t>(IndexBuffers[piece.Indices]->size() / 2U, 700));
                piece.Influences = static_cast<uint8_t>(1 + rng.Below(4));
                piece.Part = 0x100 + p;
                piece.Slot = p;
                piece.VertexKey = 20 + piece.Influences;
                actor.Pieces.push_back(piece);
            }
            made += pieces;
            Actors.push_back(std::move(actor));
        }
        for (size_t made = 0; made < particleDraws;) {
            Particles emitter;
            emitter.VertexKey = 40 + rng.Below(3);
            emitter.Count = 2 + rng.Below(24);
            emitter.Vertices = rng.Below(VertexBuffers.size());
            emitter.PerInstance = rng.Chance(0.5);
            made += emitter.Count;
            Emitters.push_back(emitter);
        }
    }

    Sm3dlPicaVulkanDrawPlan Base(uint64_t vertexKey, uint64_t fragmentKey) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = NextSubmission++;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
        plan.VertexShader.StateKey = vertexKey;
        plan.FragmentShader.StateKey = fragmentKey;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        auto& u = plan.VertexShader.Uniforms;
        // Projection (constant), selectors and the CMB material rows.
        u.Floats[0] = {1.2F, 0, 0, 0};
        u.Floats[1] = {0, 2.1F, 0, 0};
        u.Floats[2] = {0, 0, -1.0F, -2.0F};
        u.Floats[3] = {0, 0, -1.0F, 0};
        u.Floats[89] = {0, 0, 0, 0};
        u.Floats[93] = {0, 1, 2, 3};
        u.Floats[95] = {3, 4, 5, 32};
        for (size_t row : {10U, 11U, 14U, 15U, 17U, 18U}) u.Floats[row] = {1, 0, 0, 0};
        plan.FragmentShader.Uniforms.TevConstants[0] = {0.5F, 0.5F, 0.5F, 1.0F};
        return plan;
    }

    void AddMesh(Sm3dlPicaVulkanDrawPlan& plan, size_t vertices, size_t indices, uint32_t vertexCount,
                 bool versioned) {
        Sm3dlPicaVulkanVertexBinding binding;
        binding.Binding = 0;
        binding.ByteStride = 32;
        binding.SharedBytes = VertexBuffers[vertices];
        binding.SourcePhysicalAddress = 0x20000000U + static_cast<uint32_t>(vertices) * 0x10000U;
        binding.ContentVersion = 7;
        binding.ContentVersionAvailable = versioned;
        plan.VertexBindings.push_back(std::move(binding));
        plan.VertexAttributes.push_back({0, 0, Sm3dlPicaVertexFormat::Float, 3, 0});
        plan.VertexAttributes.push_back({1, 0, Sm3dlPicaVertexFormat::SignedShort, 2, 12});
        plan.VertexAttributes.push_back({2, 0, Sm3dlPicaVertexFormat::UnsignedByte, 4, 16});
        plan.Indexed = true;
        plan.IndicesAre16Bit = true;
        plan.SharedIndexBytes = IndexBuffers[indices];
        plan.IndexPhysicalAddress = 0x22000000U + static_cast<uint32_t>(indices) * 0x10000U;
        plan.IndexContentVersion = 3;
        plan.IndexContentVersionAvailable = versioned;
        plan.VertexCount = vertexCount;
        plan.State.VertexInput.PhysicalBaseAddress = 0x20000000U + static_cast<uint32_t>(vertices) * 0x10000U;
        plan.State.VertexInput.IndexPhysicalAddress = plan.IndexPhysicalAddress;
    }

    void AddTexture(Sm3dlPicaVulkanDrawPlan& plan, size_t texture) {
        Sm3dlPicaVulkanTextureBinding binding;
        binding.Slot = 0;
        binding.State.Enabled = true;
        binding.State.PhysicalAddress = 0x21000000U + static_cast<uint32_t>(texture) * 0x4000U;
        binding.State.Width = 64;
        binding.State.Height = 64;
        binding.SharedNativeBytes = Textures[texture];
        plan.Textures.push_back(std::move(binding));
    }

    // One guest frame of the scene.
    Sm3dlPicaVisualFrame Next(uint64_t sequence, Rng& rng, bool chaos) {
        ++Frame;
        Camera += 0.013F;
        const float t = static_cast<float>(Frame) * 0.05F;
        Sm3dlPicaVisualFrame frame;
        frame.Sequence = sequence;
        frame.Serial = NextSm3dlPicaVisualFrameSerial();
        auto lights = std::make_shared<Fast::Renderer3ds::PicaScenePointLights>();
        lights->Count = 3;
        for (uint32_t i = 0; i < lights->Count; ++i) {
            auto& light = lights->Lights[i];
            light.SourceIdentity = 0x500 + i;
            light.Group = i % 2;
            light.PositionWorld = {std::sin(t + i) * 50, std::cos(t + i) * 50, 10.0F * i};
            light.Color = {1, 0.8F, 0.5F};
            light.Radius = 80 + 5 * std::sin(t);
        }
        const std::shared_ptr<const Fast::Renderer3ds::PicaScenePointLights> scenePoints = lights;
        const Rows view = Rotation(Camera, std::sin(Camera) * 40, 0, -200, 1);

        for (const auto& room : Rooms) {
            auto plan = Base(room.VertexKey, room.FragmentKey);
            if (room.Cmb) plan.VertexShader.TemporalProgram = CmbProgram;
            AddMesh(plan, room.Vertices, room.Indices, room.VertexCount, room.Versioned);
            AddTexture(plan, room.Texture);
            auto modelView = view;
            modelView[0][3] += room.Phase * 10;
            Put(plan, 4, modelView);
            if (room.Offscreen) {
                plan.State.Framebuffer.ColorPhysicalAddress = kShadowColor;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            }
            if (room.Lit) {
                plan.LightBinding.ScenePoints = scenePoints;
                plan.FragmentShader.Uniforms.TevConstants[1] = {std::sin(t + room.Phase), 0.5F, 0.25F, 1};
            }
            frame.Draws.push_back(std::move(plan));
        }
        for (auto& actor : Actors) {
            actor.Heading += 0.02F * actor.Speed;
            actor.X += std::cos(actor.Heading) * actor.Speed;
            actor.Y += std::sin(actor.Heading) * actor.Speed;
            if (rng.Chance(0.04)) actor.Variant = rng.Below(actor.Pieces.size() + 1);
            if (rng.Chance(0.004)) actor.Lifetime = NextLifetime++;   // respawn
            const Rows modelView = Rotation(actor.Heading + Camera, actor.X, actor.Y, -150);
            std::array<Rows, 10> bones;
            for (size_t b = 0; b < bones.size(); ++b)
                bones[b] = Rotation(std::sin(t * (1 + 0.3F * b) + actor.Owner) * 0.6F, b * 3.0F, 0, 0,
                                    static_cast<int>(b % 3));
            for (size_t p = 0; p < actor.Pieces.size(); ++p) {
                const auto& piece = actor.Pieces[p];
                const bool swapped = actor.Variant == p + 1;
                auto plan = Base(piece.VertexKey, 120 + p % 3);
                plan.VertexShader.TemporalProgram = CmbProgram;
                AddMesh(plan, piece.Vertices, piece.Indices, piece.VertexCount, true);
                AddTexture(plan, (piece.Vertices + p) % Textures.size());
                auto& u = plan.VertexShader.Uniforms;
                u.BooleanMask = 4U | (piece.Influences > 1 ? 8U : 0U);
                u.Floats[89] = {0, 0, 0, 1};
                u.Floats[92] = {0, 0, 0, static_cast<float>(std::max<uint8_t>(piece.Influences, 2))};
                Put(plan, 4, modelView);
                for (size_t b = 0; b < bones.size(); ++b) Put(plan, 20 + 3 * b, bones[b]);
                Sm3dlPicaVulkanVertexBinding bonesBinding;
                bonesBinding.Binding = 1;
                bonesBinding.ByteStride = 4;
                bonesBinding.SharedBytes = BoneBuffers[swapped ? (piece.Bones + 1) % BoneBuffers.size()
                                                               : piece.Bones];
                plan.VertexBindings.push_back(std::move(bonesBinding));
                plan.VertexAttributes.push_back({6, 1, Sm3dlPicaVertexFormat::UnsignedByte,
                                                 std::max<uint8_t>(piece.Influences, 2), 0});
                if (actor.Native) {
                    plan.Composition.TemporalIdentity = {actor.Owner, actor.Instance,
                                                         piece.Part + (swapped ? 0x40U : 0U), piece.Slot,
                                                         actor.Lifetime};
                }
                plan.Composition.NativeActorGeometry = true;
                plan.Composition.NativeActorIdentity = actor.Owner;
                if (p == 0) plan.LightBinding.ScenePoints = scenePoints;
                frame.Draws.push_back(std::move(plan));
            }
        }
        for (auto& emitter : Emitters) {
            if (rng.Chance(0.2)) {
                emitter.Count = static_cast<size_t>(std::clamp<int64_t>(
                    static_cast<int64_t>(emitter.Count) + static_cast<int64_t>(rng.Below(5)) - 2, 1, 40));
            }
            for (size_t i = 0; i < emitter.Count; ++i) {
                auto plan = Base(emitter.VertexKey, 140);
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                Put(plan, 4, view);
                // Each particle its own value: with equal uniforms, when the count changes every place for
                // the added or removed draw costs the same up to the draw-order term, which ties exactly
                // for a gap in the middle of the list (seed 6, frame 6: gap 18 or 19 of 26). Floating-point
                // rounding then picks the gap, and the reference and the current code round alike only by
                // chance.
                plan.VertexShader.Uniforms.Floats[12] = {std::fmod(static_cast<float>(i) * 0.618034F, 1.0F), 0, 0, 0};
                Sm3dlPicaVulkanVertexBinding quad;
                quad.Binding = 0;
                quad.ByteStride = 16;
                quad.SharedBytes = VertexBuffers[emitter.Vertices];
                plan.VertexBindings.push_back(std::move(quad));
                plan.VertexAttributes.push_back({0, 0, Sm3dlPicaVertexFormat::Float, 3, 0});
                plan.VertexCount = 6;
                if (emitter.PerInstance) {
                    Sm3dlPicaVulkanVertexBinding instance;
                    instance.Binding = 1;
                    instance.ByteStride = 12;
                    instance.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
                    std::array<float, 3> position{std::sin(t + i) * 30, std::cos(t * 0.7F + i) * 30, 5};
                    instance.Bytes.resize(sizeof(position));
                    std::memcpy(instance.Bytes.data(), position.data(), sizeof(position));
                    plan.VertexBindings.push_back(std::move(instance));
                    plan.VertexAttributes.push_back({3, 1, Sm3dlPicaVertexFormat::Float, 3, 0});
                }
                plan.FragmentShader.Uniforms.TevConstants[2] = {1, 1, 1, std::fabs(std::sin(t + i))};
                frame.Draws.push_back(std::move(plan));
            }
        }
        for (size_t m = 0; m < AnimatedMeshes; ++m) {
            auto plan = Base(50, 150);
            Put(plan, 4, view);
            Sm3dlPicaVulkanVertexBinding vertices;
            vertices.Binding = 0;
            vertices.ByteStride = 12;
            const size_t count = 120 + 40 * m;
            vertices.Bytes.resize(count * 12U);
            for (size_t v = 0; v < count; ++v) {
                std::array<float, 3> p{static_cast<float>(v), std::sin(t + v * 0.1F) * 4,
                                       static_cast<float>(m)};
                std::memcpy(vertices.Bytes.data() + v * 12U, p.data(), 12U);
            }
            plan.VertexBindings.push_back(std::move(vertices));
            plan.VertexAttributes.push_back({0, 0, Sm3dlPicaVertexFormat::Float, 3, 0});
            plan.Indexed = true;
            plan.IndicesAre16Bit = false;
            plan.IndexBytes.resize(count);
            for (size_t v = 0; v < count; ++v) plan.IndexBytes[v] = static_cast<uint8_t>(v % 250);
            plan.VertexCount = static_cast<uint32_t>(count);
            plan.State.Viewport.HalfWidth = 120.0F + std::sin(t) * 0.5F * static_cast<float>(m % 2);
            if ((m % 2U) == 0U) {
                plan.State.Scissor.Mode = Sm3dlPicaScissorMode::Include;
                const uint16_t inset = static_cast<uint16_t>(10 + (Frame % 15U) * 2U);
                plan.State.Scissor.X1 = inset;
                plan.State.Scissor.Y1 = inset;
                plan.State.Scissor.X2 = static_cast<uint16_t>(230U - inset);
                plan.State.Scissor.Y2 = static_cast<uint16_t>(390U - inset);
            }
            frame.Draws.push_back(std::move(plan));
        }

        if (CameraRows) {
            for (auto& plan : frame.Draws) {
                if (!plan.VertexShader.TemporalProgram) plan.VertexShader.TemporalProgram = PlainProgram;
                auto& floats = plan.VertexShader.Uniforms.Floats;
                floats[0x56] = {1.2F, 0, 0, 0};
                floats[0x57] = {0, 2.1F, 0, 0};
                floats[0x58] = {0, 0, -1.0F, -2.0F};
                floats[0x59] = {0, 0, -1.0F, 0};
                for (size_t i = 0; i < 3; ++i) floats[0x5A + i] = view[i];
            }
        }
        if (chaos) Disturb(frame, rng);
        frame.TopTransfer.CompletionId = sequence;
        frame.TopTransfer.InputPhysicalAddress = kTopColor;
        frame.TopTransfer.AfterDrawSubmissionId = NextSubmission - 1;
        if (!rng.Chance(chaos ? 0.2 : 0.0)) {
            for (const auto& plan : frame.Draws)
                frame.StrictDrawIdentities.push_back(ComputeSm3dlPicaVisualDrawIdentity(plan));
        }
        return frame;
    }

    // Structural noise: reorders, deletions, duplicates, changed layouts,
    // ambiguous native keys, odd counts. Exercises every matching stage.
    void Disturb(Sm3dlPicaVisualFrame& frame, Rng& rng) {
        auto& draws = frame.Draws;
        if (draws.empty()) return;
        const size_t edits = rng.Below(1 + draws.size() / 8);
        for (size_t e = 0; e < edits && !draws.empty(); ++e) {
            const size_t i = rng.Below(draws.size());
            switch (rng.Below(9)) {
            case 0: draws.erase(draws.begin() + static_cast<std::ptrdiff_t>(i)); break;
            case 1: {
                auto copy = draws[i];
                copy.SubmissionId = NextSubmission++;
                draws.insert(draws.begin() + static_cast<std::ptrdiff_t>(rng.Below(draws.size() + 1)),
                             std::move(copy));
                break;
            }
            case 2: std::swap(draws[i], draws[rng.Below(draws.size())]); break;
            case 3: draws[i].VertexShader.StateKey ^= 1U; break;
            case 4: draws[i].VertexCount = static_cast<uint32_t>(rng.Below(700)); break;
            case 5: draws[i].Composition.TemporalIdentity.Slot ^= rng.Below(2); break;
            case 6: draws[i].VertexShader.Uniforms.Floats[rng.Below(96)][rng.Below(4)] = rng.Real(-4, 4); break;
            case 7: draws[i].BaseVertex = static_cast<int32_t>(rng.Below(3)); break;
            default:
                if (!draws[i].VertexBindings.empty()) {
                    auto& binding = draws[i].VertexBindings.back();
                    auto bytes = std::vector<uint8_t>(binding.ResolvedBytes().begin(), binding.ResolvedBytes().end());
                    if (!bytes.empty()) bytes[rng.Below(bytes.size())] ^= 0x11;
                    binding.SharedBytes.reset();
                    binding.ContentVersionAvailable = false;
                    binding.Bytes = std::move(bytes);
                }
                break;
            }
        }
        if (rng.Chance(0.1)) std::reverse(draws.begin(), draws.end());
    }
};

template <typename T> bool SameBits(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

bool SameFragment(const Sm3dlPicaFragmentUniformState& a, const Sm3dlPicaFragmentUniformState& b) {
    return SameBits(a.TevConstants, b.TevConstants) && SameBits(a.CombinerBufferColor, b.CombinerBufferColor) &&
           a.AlphaReference == b.AlphaReference && SameBits(a.FogColor, b.FogColor) &&
           SameBits(a.FogLut.Values(), b.FogLut.Values()) && SameBits(a.TextureLodBias, b.TextureLodBias) &&
           SameBits(a.Lighting, b.Lighting) && a.ShadowTextureBias == b.ShadowTextureBias &&
           a.ShadowOrthographic == b.ShadowOrthographic && SameBits(a.ShadowBiasConstant, b.ShadowBiasConstant) &&
           SameBits(a.ShadowBiasLinear, b.ShadowBiasLinear) && a.FragmentControl == b.FragmentControl;
}

bool SameLight(const Fast::Renderer3ds::PicaNativeLightBinding& a,
               const Fast::Renderer3ds::PicaNativeLightBinding& b) {
    const auto samePointee = [](const auto& x, const auto& y) {
        return x == y || (x && y && *x == *y);
    };
    return a.Sources == b.Sources && a.WorldToView == b.WorldToView && samePointee(a.ScenePoints, b.ScenePoints) &&
           samePointee(a.SceneDirectionals, b.SceneDirectionals) && a.Water == b.Water &&
           a.RoomShadows == b.RoomShadows;
}

void CompareStats(const Sm3dlPicaVisualTransitionStats& a, const Sm3dlPicaVisualTransitionStats& b,
                  const std::string& where) {
    const bool same =
        a.PreviousDraws == b.PreviousDraws && a.CurrentDraws == b.CurrentDraws && a.MatchedDraws == b.MatchedDraws &&
        a.StrictUniqueMatchedDraws == b.StrictUniqueMatchedDraws &&
        a.StrictOrdinalMatchedDraws == b.StrictOrdinalMatchedDraws &&
        a.StructuralOrdinalMatchedDraws == b.StructuralOrdinalMatchedDraws &&
        a.PipelineOrdinalMatchedDraws == b.PipelineOrdinalMatchedDraws &&
        a.ChangedContinuousDraws == b.ChangedContinuousDraws &&
        a.ChangedPerInstanceVertexDraws == b.ChangedPerInstanceVertexDraws &&
        a.ChangedPerVertexDraws == b.ChangedPerVertexDraws && a.AmbiguousPreviousDraws == b.AmbiguousPreviousDraws &&
        a.AmbiguousCurrentDraws == b.AmbiguousCurrentDraws && a.UnmatchedPreviousDraws == b.UnmatchedPreviousDraws &&
        a.UnmatchedCurrentDraws == b.UnmatchedCurrentDraws && a.TopTargetMatchedDraws == b.TopTargetMatchedDraws &&
        SameBits(a.MatchedDrawCoverage, b.MatchedDrawCoverage) &&
        SameBits(a.OpaqueMatchedDrawCoverage, b.OpaqueMatchedDrawCoverage) &&
        SameBits(a.MedianNormalizedContinuousDelta, b.MedianNormalizedContinuousDelta) &&
        SameBits(a.P90NormalizedContinuousDelta, b.P90NormalizedContinuousDelta) &&
        a.CameraMatchedDraws == b.CameraMatchedDraws && a.CameraDiscontinuousDraws == b.CameraDiscontinuousDraws;
    Require(same, "transition statistics differ " + where);
}

void CompareSamples(const Sm3dlPicaVisualFrameViewSample& a, const Sm3dlPicaVisualFrameViewSample& b,
                    const std::string& where) {
    Require(a.TopTransfer.CompletionId == b.TopTransfer.CompletionId &&
                a.MemoryFills.data() == b.MemoryFills.data() && a.MemoryFills.size() == b.MemoryFills.size() &&
                a.DisplayTransfers.data() == b.DisplayTransfers.data() &&
                a.DisplayTransfers.size() == b.DisplayTransfers.size(),
            "sample transfers differ " + where);
    Require(a.MatchedDraws == b.MatchedDraws && a.StrictUniqueMatchedDraws == b.StrictUniqueMatchedDraws &&
                a.StrictOrdinalMatchedDraws == b.StrictOrdinalMatchedDraws &&
                a.StructuralOrdinalMatchedDraws == b.StructuralOrdinalMatchedDraws &&
                a.PipelineOrdinalMatchedDraws == b.PipelineOrdinalMatchedDraws &&
                a.InterpolatedDraws == b.InterpolatedDraws &&
                a.InterpolatedPerInstanceVertexDraws == b.InterpolatedPerInstanceVertexDraws &&
                a.InterpolatedPerVertexDraws == b.InterpolatedPerVertexDraws,
            "sample counters differ " + where);
    Require(a.Draws.size() == b.Draws.size(), "sample draw count differs " + where);
    for (size_t i = 0; i < a.Draws.size(); ++i) {
        const auto& x = a.Draws[i];
        const auto& y = b.Draws[i];
        const std::string at = where + " draw " + std::to_string(i);
        Require(x.BasePlan == y.BasePlan, "base plan differs " + at);
        Require(x.VertexUniforms.has_value() == y.VertexUniforms.has_value() &&
                    (!x.VertexUniforms || (x.VertexUniforms->BooleanMask == y.VertexUniforms->BooleanMask &&
                                           x.VertexUniforms->Integers == y.VertexUniforms->Integers &&
                                           SameBits(x.VertexUniforms->Floats, y.VertexUniforms->Floats))),
                "vertex uniforms differ " + at);
        Require(x.FragmentUniforms.has_value() == y.FragmentUniforms.has_value() &&
                    (!x.FragmentUniforms || SameFragment(*x.FragmentUniforms, *y.FragmentUniforms)),
                "fragment uniforms differ " + at);
        Require(x.Viewport.has_value() == y.Viewport.has_value() &&
                    (!x.Viewport || (SameBits(x.Viewport->HalfWidth, y.Viewport->HalfWidth) &&
                                     SameBits(x.Viewport->HalfHeight, y.Viewport->HalfHeight) &&
                                     SameBits(x.Viewport->DepthRange, y.Viewport->DepthRange) &&
                                     SameBits(x.Viewport->NearPlane, y.Viewport->NearPlane) &&
                                     x.Viewport->CornerX == y.Viewport->CornerX &&
                                     x.Viewport->CornerY == y.Viewport->CornerY)),
                "viewport differs " + at);
        Require(x.Scissor.has_value() == y.Scissor.has_value() &&
                    (!x.Scissor || (x.Scissor->Mode == y.Scissor->Mode &&
                                    x.Scissor->X1 == y.Scissor->X1 &&
                                    x.Scissor->Y1 == y.Scissor->Y1 &&
                                    x.Scissor->X2 == y.Scissor->X2 &&
                                    x.Scissor->Y2 == y.Scissor->Y2)),
                "scissor differs " + at);
        Require(x.BlendConstantColor.has_value() == y.BlendConstantColor.has_value() &&
                    (!x.BlendConstantColor || SameBits(*x.BlendConstantColor, *y.BlendConstantColor)),
                "blend constant differs " + at);
        Require(x.LightBinding.has_value() == y.LightBinding.has_value() &&
                    (!x.LightBinding || SameLight(*x.LightBinding, *y.LightBinding)),
                "light binding differs " + at);
        Require(x.HasVertexBindingOverrides == y.HasVertexBindingOverrides, "vertex override flag differs " + at);
        if (x.HasVertexBindingOverrides) {
            Require(x.VertexBindings.size() == y.VertexBindings.size(), "vertex binding count differs " + at);
            for (size_t k = 0; k < x.VertexBindings.size(); ++k) {
                const auto& l = x.VertexBindings[k];
                const auto& r = y.VertexBindings[k];
                const auto lb = l.ResolvedBytes(), rb = r.ResolvedBytes();
                Require(l.Binding == r.Binding && l.ByteStride == r.ByteStride && l.InputRate == r.InputRate &&
                            l.ContentVersionAvailable == r.ContentVersionAvailable &&
                            l.ContentVersion == r.ContentVersion && lb.size() == rb.size() &&
                            std::equal(lb.begin(), lb.end(), rb.begin()),
                        "vertex bytes differ " + at);
            }
        }
    }
}

struct Coverage {
    uint64_t Transitions = 0, Matched = 0, StrictUnique = 0, StrictOrdinal = 0, Structural = 0, Pipeline = 0;
    uint64_t Ambiguous = 0, Unmatched = 0, Interpolated = 0, PerVertex = 0, PerInstance = 0, Carried = 0;
    uint64_t Camera = 0, Samples = 0;
};

void RunEquivalence(uint64_t seed, size_t frames, size_t targetDraws, bool chaos, Coverage& coverage,
                    bool crossThread = false) {
    SetSm3dlPicaVisualVerifyVerbatimSkip(true);
    Rng rng(seed);
    Scene scene(rng, targetDraws);
    Ref::Transition reference;
    Sm3dlPicaPreparedVisualTransition live;
    Sm3dlPicaVisualFrameViewSample referenceSample, liveSample;
    std::optional<Sm3dlPicaVisualFrame> latest;
    const std::array<float, 6> alphas{0.0F, 0.5F, 1.0F / 3.0F, 2.0F / 3.0F, 1.0F, 0.25F};
    for (size_t f = 0; f < frames; ++f) {
        auto current = scene.Next(f + 1, rng, chaos);
        if (latest) {
            const std::string where = "(seed " + std::to_string(seed) + ", frame " + std::to_string(f) + ")";
            const bool a = reference.Prepare(*latest, current);
            if (rng.Chance(0.05)) live.Reset();   // also from a reset transition
            const bool b = live.Prepare(*latest, current);
            Require(a == b && live.Ready() == b, "prepare result differs " + where);
            for (size_t i = 0; i < current.Draws.size(); ++i) {
                uint8_t ka = 0, kb = 0;
                const int64_t pa = reference.PreviousOf(i, ka);
                const int64_t pb = live.PreviousIndexOf(i, &kb);
                Require(pa == pb && (pa < 0 || ka == kb),
                        "matched pair differs " + where + " draw " + std::to_string(i));
            }
            CompareStats(reference.Stats, live.Stats(), where);
            ++coverage.Transitions;
            const auto& s = live.Stats();
            coverage.Matched += s.MatchedDraws;
            coverage.StrictUnique += s.StrictUniqueMatchedDraws;
            coverage.StrictOrdinal += s.StrictOrdinalMatchedDraws;
            coverage.Structural += s.StructuralOrdinalMatchedDraws;
            coverage.Pipeline += s.PipelineOrdinalMatchedDraws;
            coverage.Ambiguous += s.AmbiguousCurrentDraws;
            coverage.Unmatched += s.UnmatchedCurrentDraws;
            coverage.Camera += s.CameraMatchedDraws;
            const size_t samples = 2 + rng.Below(2);
            for (size_t k = 0; k < samples; ++k) {
                const float alpha = k == 0 ? 0.0F : k == 1 ? 0.5F
                                    : rng.Chance(0.5) ? alphas[rng.Below(alphas.size())] : rng.Real(0, 1);
                const bool ra = reference.Sample(*latest, current, alpha, referenceSample);
                const bool rb = crossThread
                    ? std::async(std::launch::async, [&] {
                          return live.Sample(*latest, current, alpha, liveSample);
                      }).get()
                    : live.Sample(*latest, current, alpha, liveSample);
                Require(ra == rb, "sample result differs " + where);
                if (ra) {
                    CompareSamples(referenceSample, liveSample, where + " alpha " + std::to_string(alpha));
                    ++coverage.Samples;
                    coverage.Interpolated += liveSample.InterpolatedDraws;
                    coverage.PerVertex += liveSample.InterpolatedPerVertexDraws;
                    coverage.PerInstance += liveSample.InterpolatedPerInstanceVertexDraws;
                    for (size_t i = 0; i < liveSample.Draws.size(); ++i)
                        if (live.PreviousIndexOf(i) < 0 && liveSample.Draws[i].VertexUniforms) ++coverage.Carried;
                }
            }
            // A sample of a different pair must be refused, as before.
            Sm3dlPicaVisualFrame other;
            other.Sequence = current.Sequence + 1000;
            Require(!live.Sample(*latest, other, 0.5F, liveSample), "foreign pair sampled " + where);
        }
        latest = std::move(current);
    }
}

double Milliseconds(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

void Bench(size_t targetDraws, size_t frames) {
    // The same frames for both: built first, then timed.
    Rng rng(0xBE7C4 + targetDraws);
    Scene scene(rng, targetDraws);
    std::vector<Sm3dlPicaVisualFrame> sequence;
    for (size_t f = 0; f < frames; ++f) sequence.push_back(scene.Next(f + 1, rng, false));
    size_t draws = 0;
    for (const auto& frame : sequence) draws += frame.Draws.size();
    using Clock = std::chrono::steady_clock;
    const auto run = [&](auto&& prepare, auto&& sample) {
        Sm3dlPicaVisualFrameViewSample view;
        double best = 1e30;
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto start = Clock::now();
            for (size_t f = 1; f < sequence.size(); ++f) {
                prepare(sequence[f - 1], sequence[f]);
                sample(sequence[f - 1], sequence[f], 0.0F, view);   // step frame
                sample(sequence[f - 1], sequence[f], 0.5F, view);   // in-between
            }
            best = std::min(best, Milliseconds(Clock::now() - start) / static_cast<double>(sequence.size() - 1));
        }
        return best;
    };
    Ref::Transition reference;
    const double before = run([&](const auto& a, const auto& b) { (void)reference.Prepare(a, b); },
                              [&](const auto& a, const auto& b, float alpha, auto& view) {
                                  (void)reference.Sample(a, b, alpha, view);
                              });
    Sm3dlPicaPreparedVisualTransition live;
    Sm3dlPicaVisualInterpolationTiming timing;
    const double after = run([&](const auto& a, const auto& b) { (void)live.Prepare(a, b, &timing); },
                             [&](const auto& a, const auto& b, float alpha, auto& view) {
                                 (void)live.Sample(a, b, alpha, view, &timing);
                             });
    const double transitions = 3.0 * static_cast<double>(sequence.size() - 1);
    std::printf("%zu draws/frame (avg %.0f): reference %.3f ms, current %.3f ms per guest frame "
                "(prepare+2 samples) -> %.1fx; current split: matching %.3f analysis %.3f sampling %.3f ms\n",
                targetDraws, static_cast<double>(draws) / static_cast<double>(sequence.size()), before, after,
                before / after, static_cast<double>(timing.MatchingNanoseconds) / 1e6 / transitions,
                static_cast<double>(timing.AnalysisNanoseconds) / 1e6 / transitions,
                static_cast<double>(timing.SamplingNanoseconds) / 1e6 / transitions);
}

// --prepare-bench: the live code alone, with the shipped defaults.
struct Digest {
    uint64_t Value = 1469598103934665603ULL;
    void Bytes(const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) Value = (Value ^ bytes[i]) * 1099511628211ULL;
    }
    template <typename T> void Add(const T& value) { Bytes(&value, sizeof(T)); }
};

void DigestStats(Digest& digest, const Sm3dlPicaVisualTransitionStats& s) {
    for (const size_t v : {s.PreviousDraws, s.CurrentDraws, s.MatchedDraws, s.StrictUniqueMatchedDraws,
                           s.StrictOrdinalMatchedDraws, s.StructuralOrdinalMatchedDraws,
                           s.PipelineOrdinalMatchedDraws, s.ChangedContinuousDraws, s.ChangedPerInstanceVertexDraws,
                           s.ChangedPerVertexDraws, s.AmbiguousPreviousDraws, s.AmbiguousCurrentDraws,
                           s.UnmatchedPreviousDraws, s.UnmatchedCurrentDraws, s.TopTargetMatchedDraws,
                           s.CameraMatchedDraws, s.CameraDiscontinuousDraws})
        digest.Add(static_cast<uint64_t>(v));
    for (const double v : {s.MatchedDrawCoverage, s.OpaqueMatchedDrawCoverage, s.MedianNormalizedContinuousDelta,
                           s.P90NormalizedContinuousDelta})
        digest.Add(v);
}

void DigestSample(Digest& digest, const Sm3dlPicaVisualFrameViewSample& sample, const Sm3dlPicaVisualFrame& previous,
                  const Sm3dlPicaVisualFrame& current) {
    for (const size_t v : {sample.Draws.size(), sample.MatchedDraws, sample.StrictUniqueMatchedDraws,
                           sample.StrictOrdinalMatchedDraws, sample.StructuralOrdinalMatchedDraws,
                           sample.PipelineOrdinalMatchedDraws, sample.InterpolatedDraws,
                           sample.InterpolatedPerInstanceVertexDraws, sample.InterpolatedPerVertexDraws})
        digest.Add(static_cast<uint64_t>(v));
    for (const auto& view : sample.Draws) {
        // The plan a view draws: which frame and which draw of it.
        const auto within = [&](const Sm3dlPicaVisualFrame& frame) {
            return !frame.Draws.empty() && view.BasePlan >= frame.Draws.data() &&
                   view.BasePlan < frame.Draws.data() + frame.Draws.size();
        };
        const uint64_t base = within(current)    ? static_cast<uint64_t>(view.BasePlan - current.Draws.data())
                              : within(previous) ? (1ULL << 32U) + static_cast<uint64_t>(view.BasePlan - previous.Draws.data())
                                                 : ~0ULL;
        digest.Add(base);
        const uint8_t present = static_cast<uint8_t>(
            (view.VertexUniforms ? 1U : 0U) | (view.FragmentUniforms ? 2U : 0U) | (view.Viewport ? 4U : 0U) |
            (view.Scissor ? 8U : 0U) | (view.BlendConstantColor ? 16U : 0U) | (view.LightBinding ? 32U : 0U) |
            (view.HasVertexBindingOverrides ? 64U : 0U));
        digest.Add(present);
        if (view.VertexUniforms) {
            digest.Add(view.VertexUniforms->BooleanMask);
            digest.Add(view.VertexUniforms->Integers);
            digest.Add(view.VertexUniforms->Floats);
        }
        if (view.FragmentUniforms) {
            const auto& f = *view.FragmentUniforms;
            digest.Add(f.TevConstants);
            digest.Add(f.CombinerBufferColor);
            digest.Add(f.AlphaReference);
            digest.Add(f.FogColor);
            digest.Add(f.TextureLodBias);
        }
        if (view.Viewport) {
            digest.Add(view.Viewport->HalfWidth);
            digest.Add(view.Viewport->HalfHeight);
            digest.Add(view.Viewport->DepthRange);
            digest.Add(view.Viewport->NearPlane);
            digest.Add(view.Viewport->CornerX);
            digest.Add(view.Viewport->CornerY);
        }
        if (view.Scissor) {
            digest.Add(view.Scissor->X1);
            digest.Add(view.Scissor->Y1);
            digest.Add(view.Scissor->X2);
            digest.Add(view.Scissor->Y2);
        }
        if (view.BlendConstantColor) digest.Add(*view.BlendConstantColor);
        if (view.HasVertexBindingOverrides) {
            for (const auto& binding : view.VertexBindings) {
                const auto bytes = binding.ResolvedBytes();
                digest.Add(binding.Binding);
                digest.Add(static_cast<uint64_t>(bytes.size()));
                digest.Bytes(bytes.data(), bytes.size());
            }
        }
    }
}

// Every pair, statistic and sampled view (step frame, in-between at 1/2 and
// 1/3) of a sequence, from one transition as the window keeps it.
uint64_t DigestSequence(const std::vector<Sm3dlPicaVisualFrame>& sequence) {
    Sm3dlPicaPreparedVisualTransition transition;
    Sm3dlPicaVisualTransitionOptions options;
    options.ExactStep = true;
    options.CarryUnmatched = true;
    transition.SetOptions(options);
    Sm3dlPicaVisualFrameViewSample whole, between;
    Digest digest;
    for (size_t f = 1; f < sequence.size(); ++f) {
        const auto& previous = sequence[f - 1];
        const auto& current = sequence[f];
        digest.Add(static_cast<uint8_t>(transition.Prepare(previous, current) ? 1U : 0U));
        for (size_t i = 0; i < current.Draws.size(); ++i) {
            uint8_t kind = 0xFFU;
            digest.Add(transition.PreviousIndexOf(i, &kind));
            digest.Add(kind);
        }
        DigestStats(digest, transition.Stats());
        const auto& unmatched = transition.UnmatchedStats();
        for (const size_t v : {unmatched.UnmatchedPrevious, unmatched.UnmatchedCurrent, unmatched.CarriedCurrent,
                               unmatched.InsertedPrevious, unmatched.WithoutCamera, unmatched.RowsProjectionRejected})
            digest.Add(static_cast<uint64_t>(v));
        for (const float alpha : {0.0F, 0.5F, 1.0F / 3.0F}) {
            auto& view = transition.SampleViewsWholeFrame(alpha) ? whole : between;
            const bool sampled = transition.Sample(previous, current, alpha, view);
            digest.Add(static_cast<uint8_t>(sampled ? 1U : 0U));
            if (sampled) DigestSample(digest, view, previous, current);
        }
    }
    return digest.Value;
}

struct PrepareCost {
    double Matching = 0, Analysis = 0, Sampling = 0;   // ms per guest frame
    double Total() const { return Matching + Analysis + Sampling; }
};

// Prepare and the two samples of every pair, `rounds` times over the
// sequence; the fastest round counts. `evict`: the plans are pushed out of
// the caches before every Prepare and every sample.
PrepareCost MeasurePrepare(const std::vector<Sm3dlPicaVisualFrame>& sequence, size_t rounds, bool evict) {
    Sm3dlPicaPreparedVisualTransition transition;
    Sm3dlPicaVisualTransitionOptions options;
    options.ExactStep = true;
    options.CarryUnmatched = true;
    transition.SetOptions(options);
    Sm3dlPicaVisualFrameViewSample whole, between;
    static std::vector<uint8_t> wash(96U << 20U, 1U);
    uint64_t sink = 0;
    PrepareCost best{1e30, 1e30, 1e30};
    for (size_t round = 0; round <= rounds; ++round) {   // round 0 warms the scratch
        Sm3dlPicaVisualInterpolationTiming timing;
        for (size_t f = 1; f < sequence.size(); ++f) {
            const auto push = [&] {
                if (!evict) return;
                for (size_t i = 0; i < wash.size(); i += 64U) sink += wash[i]++;
            };
            push();
            (void)transition.Prepare(sequence[f - 1], sequence[f], &timing);
            // The two host frames of a guest frame (a frame's worth of other
            // work lies between them); which of them is an in-between picture
            // depends on the lead mode.
            for (const float alpha : {0.0F, 0.5F}) {
                push();
                auto& view = transition.SampleViewsWholeFrame(alpha) ? whole : between;
                (void)transition.Sample(sequence[f - 1], sequence[f], alpha, view, &timing);
            }
        }
        const double pairs = static_cast<double>(sequence.size() - 1) * 1e6;
        const PrepareCost cost{static_cast<double>(timing.MatchingNanoseconds) / pairs,
                               static_cast<double>(timing.AnalysisNanoseconds) / pairs,
                               static_cast<double>(timing.SamplingNanoseconds) / pairs};
        if (round != 0 && cost.Total() < best.Total()) best = cost;
    }
    if (sink == 1U) std::puts("");
    return best;
}

int PrepareBench(int argc, char** argv) {
    size_t rounds = 20;
    std::optional<uint64_t> expected[2];
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--expect" && i + 2 < argc) {
            expected[0] = std::strtoull(argv[i + 1], nullptr, 16);
            expected[1] = std::strtoull(argv[i + 2], nullptr, 16);
            i += 2;
        } else {
            rounds = std::max<size_t>(1, std::strtoul(argv[i], nullptr, 10));
        }
    }
    for (size_t profile = 0; profile < 2; ++profile) {
        const bool cameraRows = profile == 1;
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(cameraRows);
        // Steady play, then the same scene with structural noise.
        std::vector<Sm3dlPicaVisualFrame> steady, noisy;
        {
            Rng rng(0x5EED0 + profile);
            Scene scene(rng, 200, cameraRows);
            for (size_t f = 0; f < 40; ++f) steady.push_back(scene.Next(f + 1, rng, false));
            for (size_t f = 0; f < 40; ++f) noisy.push_back(scene.Next(f + 41, rng, true));
            // As the plan builder does: every draw has its program's temporal
            // description (the carry of unpaired draws reads it unchecked).
            // And its exact zero masks (unused attribute loaders, uniform
            // pages of +0.0) and lighting revision, which the matching and
            // the analysis skip by.
            for (auto* frames : {&steady, &noisy}) {
                for (auto& frame : *frames) {
                    for (auto& plan : frame.Draws) {
                        if (!plan.VertexShader.TemporalProgram) plan.VertexShader.TemporalProgram = scene.PlainProgram;
                        uint16_t loaders = 0;
                        for (size_t i = 0; i < plan.State.VertexInput.Loaders.size(); ++i) {
                            const auto& loader = plan.State.VertexInput.Loaders[i];
                            bool used = loader.DataOffset != 0U || loader.PhysicalAddress != 0U ||
                                        loader.ByteStride != 0U || loader.ComponentCount != 0U;
                            for (const uint8_t component : loader.Components) used = used || component != 0U;
                            if (used) loaders = static_cast<uint16_t>(loaders | (1U << i));
                        }
                        uint32_t pages = 0;
                        const auto& floats = plan.VertexShader.Uniforms.Floats;
                        static const std::array<std::array<float, 4>, 4> zeroPage{};
                        for (size_t page = 0; page < floats.size() / 4U; ++page) {
                            if (std::memcmp(&floats[page * 4U], zeroPage.data(), sizeof(zeroPage)) != 0)
                                pages |= 1U << page;
                        }
                        // No draw of this scene uses fragment lighting.
                        plan.FragmentShader.Uniforms.LightingRevision = kSm3dlPicaLightingDisabledRevision;
                        plan.NonZeroLoaderMask = loaders;
                        plan.VertexFloatUniformNonZeroPageMask = pages;
                        plan.DeferredMetaValid.Value = true;
                    }
                }
            }
        }
        Digest digest;
        digest.Add(DigestSequence(steady));
        digest.Add(DigestSequence(noisy));
        Digest again;
        again.Add(DigestSequence(steady));
        again.Add(DigestSequence(noisy));
        Require(digest.Value == again.Value, "two transitions fed the same frames differ");
        size_t draws = 0;
        for (const auto& frame : steady) draws += frame.Draws.size();
        const char* name = cameraRows ? "generic profile (camera rows)" : "first title profile";
        std::printf("%s: %.0f draws/frame, digest %016llx\n", name,
                    static_cast<double>(draws) / static_cast<double>(steady.size()),
                    static_cast<unsigned long long>(digest.Value));
        if (expected[profile]) {
            Require(*expected[profile] == digest.Value, std::string("digest differs from the expected one: ") + name);
        }
        for (const bool evict : {false, true}) {
            const auto cost = MeasurePrepare(steady, evict ? std::max<size_t>(1, rounds / 4) : rounds, evict);
            std::printf("  %-18s matching %.4f analysis %.4f sampling %.4f total %.4f ms per guest frame\n",
                        evict ? "plans out of cache" : "caches warm", cost.Matching, cost.Analysis, cost.Sampling,
                        cost.Total());
        }
    }
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    std::puts("sm3dl_native_pica_visual_frame_equivalence_tests --prepare-bench: ok");
    return 0;
}

void TestSyntheticLightingRevisionMemo() {
    Rng rng(0x4C1647ULL);
    Scene scene(rng, 8U);
    auto prev = scene.Next(1U, rng, false);
    auto cur = scene.Next(2U, rng, false);
    Require(prev.Draws.size() >= 4U && cur.Draws.size() >= 4U, "lighting memo test needs >= 4 draws");
    // Ensure draws 0..2 share identical non-zero (prevRev, curRev) lighting pairs
    // with differing lighting values, while draw 3 has lighting disabled.
    const uint64_t kPrevRev = 10001ULL | kSm3dlPicaLightingRevisionCleanBit;
    const uint64_t kCurRev = 10002ULL | kSm3dlPicaLightingRevisionCleanBit;
    for (size_t i = 0; i < 3U; ++i) {
        auto& pL = prev.Draws[i].FragmentShader.Uniforms;
        auto& cL = cur.Draws[i].FragmentShader.Uniforms;
        pL.Lighting = {};
        cL.Lighting = {};
        pL.Lighting.GlobalAmbient = {0.2F, 0.4F, 0.6F, 1.0F};
        cL.Lighting.GlobalAmbient = {0.8F, 0.6F, 0.2F, 1.0F};
        pL.Lighting.Diffuse[0] = {0.1F, 0.2F, 0.3F, 1.0F};
        cL.Lighting.Diffuse[0] = {0.9F, 0.8F, 0.7F, 1.0F};
        pL.LightingRevision = kPrevRev;
        cL.LightingRevision = kCurRev;
    }
    prev.Draws[3].FragmentShader.Uniforms.LightingRevision = kSm3dlPicaLightingDisabledRevision;
    cur.Draws[3].FragmentShader.Uniforms.LightingRevision = kSm3dlPicaLightingDisabledRevision;
    cur.Draws[3].FragmentShader.Uniforms.FogColor = {0.9F, 0.1F, 0.2F, 1.0F};
    prev.Draws[3].FragmentShader.Uniforms.FogColor = {0.1F, 0.9F, 0.8F, 1.0F};

    Sm3dlPicaPreparedVisualTransition tr;
    Require(tr.Prepare(prev, cur), "lighting memo Prepare failed");
    Sm3dlPicaVisualFrameViewSample sampleA, sampleB;
    Require(tr.Sample(prev, cur, 0.5F, sampleA), "lighting memo Sample A failed");
    Require(tr.Sample(prev, cur, 0.25F, sampleB), "lighting memo Sample B failed");

    uint64_t sharedRevA = 0U;
    uint64_t sharedRevB = 0U;
    size_t checkedShared = 0U;
    for (size_t i = 0; i < 3U && i < sampleA.Draws.size(); ++i) {
        if (!sampleA.Draws[i].FragmentUniforms.has_value()) continue;
        const auto& fA = *sampleA.Draws[i].FragmentUniforms;
        const auto& fB = *sampleB.Draws[i].FragmentUniforms;
        Require(fA.LightingRevision != 0U &&
                    fA.LightingRevision != kSm3dlPicaLightingDisabledRevision &&
                    (fA.LightingRevision & kSm3dlPicaLightingRevisionCleanBit) == 0U,
                "synthetic LightingRevision must be non-zero, non-disabled, non-clean-bit");
        Require(std::fabs(fA.Lighting.GlobalAmbient[0] - 0.5F) < 1.0e-5F &&
                    std::fabs(fB.Lighting.GlobalAmbient[0] - 0.35F) < 1.0e-5F,
                "interpolated lighting values mismatch");
        if (sharedRevA == 0U) {
            sharedRevA = fA.LightingRevision;
            sharedRevB = fB.LightingRevision;
        } else {
            Require(fA.LightingRevision == sharedRevA,
                    "draws sharing (prevRev, curRev) in one sample must share synthetic LightingRevision");
            Require(fB.LightingRevision == sharedRevB,
                    "draws sharing (prevRev, curRev) in second sample must share synthetic LightingRevision");
        }
        ++checkedShared;
    }
    Require(checkedShared >= 2U, "expected >= 2 shared-lighting draws in sample");
    Require(sharedRevA != sharedRevB && sharedRevB > sharedRevA,
            "separate Sample calls must mint distinct monotonic synthetic LightingRevisions");
    if (sampleA.Draws.size() > 3U && sampleA.Draws[3].FragmentUniforms.has_value()) {
        Require(sampleA.Draws[3].FragmentUniforms->LightingRevision ==
                    kSm3dlPicaLightingDisabledRevision,
                "disabled lighting draw must retain kSm3dlPicaLightingDisabledRevision");
    }
}

void TestNonNw4cFlatOrthoUvGuard() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    const auto nearVal = [](float a, float b, float tol = 1.0e-4F) { return std::fabs(a - b) < tol; };
    const auto sampleRow = [](const Sm3dlPicaVisualFrameViewSample& sample, size_t idx, size_t row, size_t comp) {
        const auto& view = sample.Draws[idx];
        const auto& floats =
            view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
        return floats[row][comp];
    };
    const auto sampleVertFloat = [](const Sm3dlPicaVisualFrameViewSample& sample, size_t drawIdx, size_t byteOff) {
        const auto& view = sample.Draws[drawIdx];
        const auto bytes = (view.HasVertexBindingOverrides && !view.VertexBindings.empty())
                               ? view.VertexBindings[0].ResolvedBytes()
                               : view.BasePlan->VertexBindings[0].ResolvedBytes();
        float v = 0.0F;
        std::memcpy(&v, bytes.data() + byteOff, sizeof(v));
        return v;
    };
    const auto makeQuadPlan = [](uint64_t subId, uint64_t vkey, uint64_t fkey, float posX, float u0,
                                 bool depthTest, Sm3dlPicaCompareFunction depthCmp, uint8_t widePlacement,
                                 bool perspective, size_t projRow, float uvUniform, float tevAlpha) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
        plan.VertexShader.StateKey = vkey;
        plan.FragmentShader.StateKey = fkey;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 480U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 240.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.Viewport.WidePlacement = widePlacement;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Depth.TestEnabled = depthTest;
        plan.State.OutputMerger.Depth.Compare = depthCmp;
        plan.VertexCount = 4U;

        struct QuadVert {
            float x, y, z;
            float u, v;
        };
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = 0U;
        vb.ByteStride = sizeof(QuadVert);
        vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        vb.Bytes.resize(4U * sizeof(QuadVert));
        for (size_t i = 0U; i < 4U; ++i) {
            QuadVert vert{posX + (i % 2U == 0U ? 0.0F : 8.0F), (i < 2U ? 0.0F : 11.0F), 0.0F,
                          u0 + (i % 2U == 0U ? 0.0F : 8.0F / 512.0F), (i < 2U ? 0.0F : 11.0F / 256.0F)};
            std::memcpy(vb.Bytes.data() + i * sizeof(QuadVert), &vert, sizeof(QuadVert));
        }
        plan.VertexBindings.push_back(std::move(vb));
        plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
        plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});

        auto& fl = plan.VertexShader.Uniforms.Floats;
        if (projRow + 3U < fl.size()) {
            if (perspective) {
                fl[projRow + 0U] = {1.2F, 0.0F, 0.0F, 0.0F};
                fl[projRow + 1U] = {0.0F, 2.0F, 0.0F, 0.0F};
                fl[projRow + 2U] = {0.0F, 0.0F, -1.0F, -2.0F};
                fl[projRow + 3U] = {0.0F, 0.0F, -1.0F, 0.0F};
            } else {
                // Standard 3DS rotated 2D orthographic projection.
                fl[projRow + 0U] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
                fl[projRow + 1U] = {1.0F / 200.0F, 0.0F, 0.0F, -1.0F};
                fl[projRow + 2U] = {0.0F, 0.0F, -1.0F, 0.0F};
                fl[projRow + 3U] = {0.0F, 0.0F, 0.0F, 1.0F};
            }
        }
        // Uniform row 10: UV scroll / transform translation offset.
        fl[10U] = {uvUniform, 0.0F, 0.0F, 1.0F};
        plan.FragmentShader.Uniforms.TevConstants[0] = {1.0F, 1.0F, 1.0F, tevAlpha};
        return plan;
    };

    // Custom PICA vertex shader with DP4 projection at c16..c19 -> o0.
    auto customOrthoProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    customOrthoProg->OutputSemantics[0] = {0U, 0U};
    customOrthoProg->OutputSemantics[1] = {0U, 1U};
    customOrthoProg->OutputSemantics[2] = {0U, 2U};
    customOrthoProg->OutputSemantics[3] = {0U, 3U};
    const auto dp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2) -> uint32_t {
        return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | (((0x20U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
    };
    customOrthoProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        dp4(0U, 16U, 0U), dp4(0U, 17U, 0U), dp4(0U, 18U, 0U), dp4(0U, 19U, 0U), 0x22U << 26U,
    });

    constexpr float kDigitStep = 11.0F / 512.0F;
    Sm3dlPicaVisualFrame prev, cur;
    prev.Sequence = 801U;
    cur.Sequence = 802U;
    prev.TopTransfer.InputPhysicalAddress = kTopColor;
    cur.TopTransfer.InputPhysicalAddress = kTopColor;

    // Draw 0: 2D ortho HUD digit quad (c0..c3 ortho, depthless, WidePlacement=0) with UV uniform jump + TEV fade.
    prev.Draws.push_back(makeQuadPlan(1U, 1001U, 2001U, 118.0F, 91.0F / 512.0F, false,
                                      Sm3dlPicaCompareFunction::Always, 0U, false, 0U, 0.0F, 0.2F));
    cur.Draws.push_back(makeQuadPlan(101U, 1001U, 2001U, 118.0F, 91.0F / 512.0F, false,
                                     Sm3dlPicaCompareFunction::Always, 0U, false, 0U, kDigitStep, 0.8F));

    // Draw 1: Pass-through 2D NDC HUD quad (no projection matrix in uniforms, WidePlacement=2) with uniform UV jump.
    prev.Draws.push_back(makeQuadPlan(2U, 1002U, 2002U, 118.0F, 91.0F / 512.0F, false,
                                      Sm3dlPicaCompareFunction::Always, 2U, false, 96U, 0.1F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(102U, 1002U, 2002U, 118.0F, 91.0F / 512.0F, false,
                                     Sm3dlPicaCompareFunction::Always, 2U, false, 96U, 0.1F + kDigitStep, 1.0F));

    // Draw 2: 2D ortho HUD quad with per-vertex UV swap (positions unchanged, UVs step by +11/512).
    prev.Draws.push_back(makeQuadPlan(3U, 1003U, 2003U, 40.0F, 0.0F, false,
                                      Sm3dlPicaCompareFunction::Always, 2U, false, 0U, 0.0F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(103U, 1003U, 2003U, 40.0F, kDigitStep, false,
                                     Sm3dlPicaCompareFunction::Always, 2U, false, 0U, 0.0F, 1.0F));

    // Draw 3: 2D ortho HUD quad with PICA reg 0x107 leftover depth_write=1 (TestEnabled=true, Compare=Always).
    prev.Draws.push_back(makeQuadPlan(4U, 1004U, 2004U, 20.0F, 0.0F, true,
                                      Sm3dlPicaCompareFunction::Always, 0U, false, 0U, 0.0F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(104U, 1004U, 2004U, 20.0F, 0.0F, true,
                                     Sm3dlPicaCompareFunction::Always, 0U, false, 0U, kDigitStep, 1.0F));

    // Draw 4: 2D ortho HUD quad with non-standard c16..c19 projection (discovered via DP4 scan, WidePlacement=0).
    {
        auto p = makeQuadPlan(5U, 1005U, 2005U, 20.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 0U, false, 16U, 0.0F, 1.0F);
        auto c = makeQuadPlan(105U, 1005U, 2005U, 20.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 0U, false, 16U, kDigitStep, 1.0F);
        p.VertexShader.TemporalProgram = customOrthoProg;
        c.VertexShader.TemporalProgram = customOrthoProg;
        prev.Draws.push_back(std::move(p));
        cur.Draws.push_back(std::move(c));
    }

    // Draw 5: 3D perspective world draw (depth-tested) -> MUST keep smooth 60 FPS uniform & vertex blending.
    prev.Draws.push_back(makeQuadPlan(6U, 1006U, 2006U, 10.0F, 0.0F, true,
                                      Sm3dlPicaCompareFunction::Less, 1U, true, 0U, 1.0F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(106U, 1006U, 2006U, 20.0F, 0.0F, true,
                                     Sm3dlPicaCompareFunction::Less, 1U, true, 0U, 3.0F, 1.0F));

    // Draw 6: Depthless 3D perspective draw (e.g. skybox/flare with c0..c3 perspective, c4..c6 modelview,
    // and c7={0,0,0,1}) -> MUST NOT be mistaken for ortho at c4..c7; MUST blend smoothly at 60 FPS.
    {
        auto p = makeQuadPlan(7U, 1007U, 2007U, 10.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 1U, true, 0U, 2.0F, 1.0F);
        auto c = makeQuadPlan(107U, 1007U, 2007U, 10.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 1U, true, 0U, 6.0F, 1.0F);
        for (auto* d : {&p, &c}) {
            d->VertexShader.Uniforms.Floats[4U] = {1.0F, 0.0F, 0.0F, 0.0F};
            d->VertexShader.Uniforms.Floats[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
            d->VertexShader.Uniforms.Floats[6U] = {0.0F, 0.0F, 1.0F, -10.0F};
            d->VertexShader.Uniforms.Floats[7U] = {0.0F, 0.0F, 0.0F, 1.0F};
        }
        prev.Draws.push_back(std::move(p));
        cur.Draws.push_back(std::move(c));
    }

    // Draw 7: Depth-tested 2.5D orthographic world draw -> MUST keep smooth 60 FPS blending.
    prev.Draws.push_back(makeQuadPlan(8U, 1008U, 2008U, 10.0F, 0.0F, true,
                                      Sm3dlPicaCompareFunction::LessOrEqual, 1U, false, 0U, 4.0F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(108U, 1008U, 2008U, 10.0F, 0.0F, true,
                                     Sm3dlPicaCompareFunction::LessOrEqual, 1U, false, 0U, 8.0F, 1.0F));

    // Draw 8: 2D ortho HUD panel with smooth per-vertex position slide and byte-identical UVs.
    prev.Draws.push_back(makeQuadPlan(9U, 1009U, 2009U, 100.0F, 0.25F, false,
                                      Sm3dlPicaCompareFunction::Always, 2U, false, 0U, 0.0F, 1.0F));
    cur.Draws.push_back(makeQuadPlan(109U, 1009U, 2009U, 112.0F, 0.25F, false,
                                     Sm3dlPicaCompareFunction::Always, 2U, false, 0U, 0.0F, 1.0F));

    // Draw 9: Perspective-projection relocated upper HUD / letterbox draw tagged with
    // CompositionDomain::Ui by CtrWidescreenFilter (WidePlacement=1, perspective=true)
    // -> MUST be treated as flat UI so discrete UV / bar jumps never half-blend!
    {
        auto p = makeQuadPlan(10U, 1010U, 2010U, 20.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 1U, true, 0U, 0.0F, 1.0F);
        auto c = makeQuadPlan(110U, 1010U, 2010U, 20.0F, 0.0F, false,
                              Sm3dlPicaCompareFunction::Always, 1U, true, 0U, kDigitStep, 1.0F);
        p.CompositionDomain = Sm3dlPicaCompositionDomain::Ui;
        c.CompositionDomain = Sm3dlPicaCompositionDomain::Ui;
        prev.Draws.push_back(std::move(p));
        cur.Draws.push_back(std::move(c));
    }

    for (const int policy : {1, 0}) {
        SetSm3dlPicaVisualWeakPairPolicy(policy);
        Sm3dlPicaPreparedVisualTransition tr;
        Require(tr.Prepare(prev, cur), "non-NW4C 2D ortho UV guard Prepare failed");
        Sm3dlPicaVisualFrameViewSample viewSample;
        Require(tr.Sample(prev, cur, 0.5F, viewSample) && viewSample.Draws.size() == cur.Draws.size(),
                "non-NW4C 2D ortho UV guard ViewSample failed");

        Sm3dlPicaVisualTransitionStats directStats;
        Sm3dlPicaVisualFrameSample directSample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, directStats, directSample) &&
                    directSample.Draws.size() == cur.Draws.size(),
                "non-NW4C 2D ortho UV guard direct Sample failed");

        // Draws 0, 1, 3, 4: 2D ortho UV uniform scrolls MUST snap to current (never half-blend!).
        Require(nearVal(sampleRow(viewSample, 0U, 10U, 0U), kDigitStep) &&
                    nearVal(directSample.Draws[0U].VertexShader.Uniforms.Floats[10U][0], kDigitStep),
                "2D ortho c0..c3 UV uniform must snap to current digit instead of half-blending");
        Require(viewSample.Draws[0U].FragmentUniforms.has_value() &&
                    nearVal(viewSample.Draws[0U].FragmentUniforms->TevConstants[0][3], 0.5F) &&
                    nearVal(directSample.Draws[0U].FragmentShader.Uniforms.TevConstants[0][3], 0.5F),
                "2D ortho HUD fragment alpha fade must still interpolate smoothly at 60 FPS");
        Require(nearVal(sampleRow(viewSample, 1U, 10U, 0U), 0.1F + kDigitStep) &&
                    nearVal(directSample.Draws[1U].VertexShader.Uniforms.Floats[10U][0], 0.1F + kDigitStep),
                "WidePlacement=2 pass-through 2D NDC UV uniform must snap to current");
        Require(nearVal(sampleVertFloat(viewSample, 2U, 12U), kDigitStep),
                "2D ortho per-vertex UV swap must snap to current instead of half-blending glyphs");
        {
            float directU = 0.0F;
            std::memcpy(&directU, directSample.Draws[2U].VertexBindings[0].ResolvedBytes().data() + 12U, sizeof(directU));
            Require(nearVal(directU, kDigitStep),
                    "2D ortho per-vertex UV swap (direct sample) must snap to current");
        }
        Require(nearVal(sampleRow(viewSample, 3U, 10U, 0U), kDigitStep) &&
                    nearVal(directSample.Draws[3U].VertexShader.Uniforms.Floats[10U][0], kDigitStep),
                "2D ortho with DepthCompare=Always (leftover depth_write) must snap UV uniform");
        Require(nearVal(sampleRow(viewSample, 4U, 10U, 0U), kDigitStep) &&
                    nearVal(directSample.Draws[4U].VertexShader.Uniforms.Floats[10U][0], kDigitStep),
                "2D ortho with DP4 projection at c16..c19 must snap UV uniform");

        // Draws 5, 6, 7: 3D perspective, depthless 3D perspective, and depth-tested 2.5D ortho MUST keep 60 FPS blending!
        Require(nearVal(sampleRow(viewSample, 5U, 10U, 0U), 2.0F) &&
                    nearVal(directSample.Draws[5U].VertexShader.Uniforms.Floats[10U][0], 2.0F) &&
                    nearVal(sampleVertFloat(viewSample, 5U, 0U), 15.0F),
                "3D perspective depth-tested draw must keep smooth 60 FPS uniform and vertex interpolation");
        Require(nearVal(sampleRow(viewSample, 6U, 10U, 0U), 4.0F) &&
                    nearVal(directSample.Draws[6U].VertexShader.Uniforms.Floats[10U][0], 4.0F),
                "depthless 3D perspective draw with c4..c6 modelview + c7={0,0,0,1} must keep smooth 60 FPS blending");
        Require(nearVal(sampleRow(viewSample, 7U, 10U, 0U), 6.0F) &&
                    nearVal(directSample.Draws[7U].VertexShader.Uniforms.Floats[10U][0], 6.0F),
                "depth-tested 2.5D orthographic world draw must keep smooth 60 FPS blending");

        // Draw 8: under shipping policy 1, 2D ortho position-only slide with identical UVs keeps 60 FPS smoothness.
        if (policy == 1) {
            Require(nearVal(sampleVertFloat(viewSample, 8U, 0U), 106.0F) &&
                        nearVal(sampleVertFloat(viewSample, 8U, 12U), 0.25F),
                    "2D ortho position-only slide with identical UVs must still interpolate smoothly at 60 FPS");
        }
        // Draw 9: perspective HUD/letterbox tagged CompositionDomain::Ui MUST snap UV uniform.
        Require(nearVal(sampleRow(viewSample, 9U, 10U, 0U), kDigitStep) &&
                    nearVal(directSample.Draws[9U].VertexShader.Uniforms.Floats[10U][0], kDigitStep),
                "perspective HUD draw tagged CompositionDomain::Ui must snap UV uniform instead of half-blending");
    }
    SetSm3dlPicaVisualWeakPairPolicy(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
}

void TestNonNw4cCameraCutDetection() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    constexpr uint32_t kTopColor = 0x18000000U;
    const auto dp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2) -> uint32_t {
        return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | (((0x20U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
    };
    // Generic non-NW4C 3D shader: DP4 view c4..c6 (v0 -> r0), DP4 proj c0..c3 (r0 -> o0),
    // no Hooks.Transform detected.
    auto generic3dProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    generic3dProg->OutputSemantics[0] = {0U, 0U};
    generic3dProg->OutputSemantics[1] = {0U, 1U};
    generic3dProg->OutputSemantics[2] = {0U, 2U};
    generic3dProg->OutputSemantics[3] = {0U, 3U};
    generic3dProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        dp4(0x10U, 4U, 0U), dp4(0x10U, 5U, 0U), dp4(0x10U, 6U, 0U),
        dp4(0U, 0U, 0x10U), dp4(0U, 1U, 0x10U), dp4(0U, 2U, 0x10U), dp4(0U, 3U, 0x10U),
        0x22U << 26U,
    });
    auto skinnedProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>(*generic3dProg);
    skinnedProg->UsesAddressRegister = true;
    const auto dp4Indexed = [](uint32_t dest, uint32_t idxReg, uint32_t cRow, uint32_t src2) -> uint32_t {
        return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | ((idxReg & 0x3U) << 19U) |
               (((0x20U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
    };
    skinnedProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        dp4Indexed(0x10U, 1U, 4U, 0U), dp4Indexed(0x10U, 1U, 5U, 0U), dp4Indexed(0x10U, 1U, 6U, 0U),
        dp4(0U, 0U, 0x10U), dp4(0U, 1U, 0x10U), dp4(0U, 2U, 0x10U), dp4(0U, 3U, 0x10U),
        0x22U << 26U,
    });

    const auto make3dDraw = [&](uint64_t subId, uint64_t vkey, float yawRad, float eyeX,
                                bool uiDomain, bool blendEnabled, bool depthWrite,
                                std::shared_ptr<Sm3dlPicaTemporalVertexProgram> prog) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = uiDomain ? Sm3dlPicaCompositionDomain::Ui : Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
        plan.VertexShader.StateKey = vkey;
        plan.FragmentShader.StateKey = 3000U + vkey;
        plan.VertexShader.TemporalProgram = std::move(prog);
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 480U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 240.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.Viewport.WidePlacement = 1U;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Blend.Enabled = blendEnabled;
        plan.State.OutputMerger.Depth.TestEnabled = depthWrite;
        plan.State.OutputMerger.Depth.WriteEnabled = depthWrite;
        plan.State.OutputMerger.Depth.Compare =
            depthWrite ? Sm3dlPicaCompareFunction::Less : Sm3dlPicaCompareFunction::Always;
        plan.VertexCount = 3U;
        auto& fl = plan.VertexShader.Uniforms.Floats;
        fl[0U] = {1.2F, 0.0F, 0.0F, 0.0F};
        fl[1U] = {0.0F, 2.0F, 0.0F, 0.0F};
        fl[2U] = {0.0F, 0.0F, -1.002F, -2.002F};
        fl[3U] = {0.0F, 0.0F, -1.0F, 0.0F};
        const float c = std::cos(yawRad);
        const float s = std::sin(yawRad);
        fl[4U] = {c, 0.0F, s, -(c * eyeX)};
        fl[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
        fl[6U] = {-s, 0.0F, c, s * eyeX};
        return plan;
    };

    // 1. Smooth small orbit step: CameraMatchedDraws == 1 (only opaque depth-tested rigid world draw),
    //    CameraDiscontinuousDraws == 0; UI / blended / depthless / skinned draws excluded.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 901U;
        cur.Sequence = 902U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(make3dDraw(1U, 4001U, 0.00F, 0.0F, false, false, true, generic3dProg));
        cur.Draws.push_back(make3dDraw(11U, 4001U, 0.05F, 1.0F, false, false, true, generic3dProg));
        // Excluded draws: UI, blended, depthless, skinned.
        prev.Draws.push_back(make3dDraw(2U, 4002U, 0.00F, 0.0F, true, false, true, generic3dProg));
        cur.Draws.push_back(make3dDraw(12U, 4002U, 1.50F, 200.0F, true, false, true, generic3dProg));
        prev.Draws.push_back(make3dDraw(3U, 4003U, 0.00F, 0.0F, false, true, true, generic3dProg));
        cur.Draws.push_back(make3dDraw(13U, 4003U, 1.50F, 200.0F, false, true, true, generic3dProg));
        prev.Draws.push_back(make3dDraw(4U, 4004U, 0.00F, 0.0F, false, false, false, generic3dProg));
        cur.Draws.push_back(make3dDraw(14U, 4004U, 1.50F, 200.0F, false, false, false, generic3dProg));
        prev.Draws.push_back(make3dDraw(5U, 4005U, 0.00F, 0.0F, false, false, true, skinnedProg));
        cur.Draws.push_back(make3dDraw(15U, 4005U, 1.50F, 200.0F, false, false, true, skinnedProg));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameSample sample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, stats, sample),
                "non-NW4C smooth orbit AnalyzeAndSample failed");
        Require(stats.CameraMatchedDraws == 1U && stats.CameraDiscontinuousDraws == 0U,
                "non-NW4C smooth orbit must measure only the opaque rigid 3D draw and report continuous");
    }

    // 2. 1-frame camera cut / warp (> 60 deg yaw snap + jump): must flag CameraDiscontinuousDraws == 1.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 903U;
        cur.Sequence = 904U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(make3dDraw(1U, 4001U, 0.0F, 0.0F, false, false, true, generic3dProg));
        cur.Draws.push_back(make3dDraw(11U, 4001U, 1.4F, 120.0F, false, false, true, generic3dProg));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameSample sample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, stats, sample),
                "non-NW4C camera cut AnalyzeAndSample failed");
        Require(stats.CameraMatchedDraws == 1U && stats.CameraDiscontinuousDraws == 1U,
                "non-NW4C camera warp/cut must be detected via CameraDiscontinuousDraws");
    }

    // 3. Permuted DP4 projection (c0, c1, c3, c2) + View (c4..c6) + World (c8..c10):
    //    must measure CameraMatchedDraws == 1 AND spatially pair multi-draw groups
    //    when a frustum-culled rock shifts draw ordinals.
    {
        auto permProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        permProg->UsesWorldProjectionRows = false;
        permProg->OutputSemantics[0] = {0U, 0U};
        permProg->OutputSemantics[1] = {0U, 1U};
        permProg->OutputSemantics[2] = {0U, 2U};
        permProg->OutputSemantics[3] = {0U, 3U};
        permProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            // uWorld (c8..c10): r17 = uWorld * r16
            dp4(17U, 8U, 16U), dp4(17U, 9U, 16U), dp4(17U, 10U, 16U),
            // uView (c4..c6): r18 = uView * r17
            dp4(18U, 4U, 17U), dp4(18U, 5U, 17U), dp4(18U, 6U, 17U),
            // uProjection (c0, c1, c3, c2 permuted): o0 = uProjection * r18
            dp4(0U, 0U, 18U), dp4(0U, 1U, 18U), dp4(0U, 3U, 18U), dp4(0U, 2U, 18U),
            0x21U << 26U,
        });
        const auto makeRock = [&](uint64_t subId, float wx, float wy, float wz) {
            auto d = make3dDraw(subId, 5001U, 0.0F, 0.0F, false, false, true, permProg);
            d.VertexCount = 24U;
            auto& fl = d.VertexShader.Uniforms.Floats;
            // Camera at (0, 0, 20) looking down -Z.
            fl[4U] = {1.0F, 0.0F, 0.0F, 0.0F};
            fl[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
            fl[6U] = {0.0F, 0.0F, 1.0F, -20.0F};
            // World matrix at c8..c10.
            fl[8U] = {1.0F, 0.0F, 0.0F, wx};
            fl[9U] = {0.0F, 1.0F, 0.0F, wy};
            fl[10U] = {0.0F, 0.0F, 1.0F, wz};
            return d;
        };
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 905U;
        cur.Sequence = 906U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        // Prev has Rock A at x=-8, Rock B at x=+8. Cur culls Rock A, leaving only Rock B at x=+8.1.
        prev.Draws.push_back(makeRock(1U, -8.0F, 0.0F, 0.0F));
        prev.Draws.push_back(makeRock(2U, 8.0F, 0.0F, 0.0F));
        cur.Draws.push_back(makeRock(11U, 8.1F, 0.0F, 0.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameSample sample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, stats, sample),
                "permuted DP4 spatial pairing AnalyzeAndSample failed");
        Require(stats.CameraMatchedDraws == 1U && stats.CameraDiscontinuousDraws == 0U,
                "permuted DP4 projection (c0,c1,c3,c2) must measure camera delta");
        Require(sample.Draws.size() == 1U, "expected 1 rock draw in cur");
        const float midX = sample.Draws[0].VertexShader.Uniforms.Floats[8U][3];
        Require(std::fabs(midX - 8.05F) < 0.05F,
                "non-NW4C spatial world pairing must match Rock B to Rock B (not culled Rock A)");
    }

    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
}

void TestNonNw4cParticleCameraCarry() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    SetSm3dlPicaVisualCarryCameraRowsOverride(0);
    SetSm3dlPicaVisualCarryParticlesOverride(1);

    constexpr uint32_t kTopColor = 0x18650000U;
    const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                           uint32_t desc) -> uint32_t {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
               ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    const auto swizDesc = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    const auto swizDescWzyxSrc2 = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0xE4U << 14U) | (0x1BU << 23U);
    };
    const std::array<std::array<float, 4>, 4> sceneProj{{{0.0F, 2.4142136F, 0.0F, 0.0F},
                                                         {-1.4485281F, 0.0F, 0.0F, 0.0F},
                                                         {0.0F, 0.0F, -1.001001F, -10.01001F},
                                                         {0.0F, 0.0F, -1.0F, 0.0F}}};

    // Generic non-NW4C 3D DP4 world shader: DP4 view c4..c6 (v0 -> r0), DP4 proj c0..c3 (r0 -> o0).
    auto dp4DonorProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    dp4DonorProg->UsesWorldProjectionRows = false;
    dp4DonorProg->OutputSemantics[0] = {0U, 0U};
    dp4DonorProg->OutputSemantics[1] = {0U, 1U};
    dp4DonorProg->OutputSemantics[2] = {0U, 2U};
    dp4DonorProg->OutputSemantics[3] = {0U, 3U};
    dp4DonorProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        f1Addr(0x02U, 16U, 0U, 32U + 4U, 0U, 1U),
        f1Addr(0x02U, 16U, 0U, 32U + 5U, 0U, 2U),
        f1Addr(0x02U, 16U, 0U, 32U + 6U, 0U, 3U),
        f1Addr(0x02U, 0U, 0U, 32U + 0U, 16U, 1U),
        f1Addr(0x02U, 0U, 0U, 32U + 1U, 16U, 2U),
        f1Addr(0x02U, 0U, 0U, 32U + 2U, 16U, 3U),
        f1Addr(0x02U, 0U, 0U, 32U + 3U, 16U, 4U),
        0x22U << 26U,
    });
    dp4DonorProg->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
    });

    // Indexed particle batch shader: mova a0.x, v0.x; dp4 r0, c32..34[a0.x], v1; dp4 o0, c0..3, r0.wzyx.
    auto particleProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    particleProg->UsesWorldProjectionRows = false;
    particleProg->UsesAddressRegister = true;
    particleProg->OutputSemantics[0] = {0U, 0U};
    particleProg->OutputSemantics[1] = {0U, 1U};
    particleProg->OutputSemantics[2] = {0U, 2U};
    particleProg->OutputSemantics[3] = {0U, 3U};
    particleProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        f1Addr(0x12U, 0U, 0U, 0U, 0U, 1U),
        f1Addr(0x02U, 16U, 1U, 32U + 32U, 1U, 1U),
        f1Addr(0x02U, 16U, 1U, 32U + 33U, 1U, 2U),
        f1Addr(0x02U, 16U, 1U, 32U + 34U, 1U, 3U),
        f1Addr(0x13U, 16U, 0U, 32U + 4U, 0U, 4U),
        f1Addr(0x02U, 0U, 0U, 32U + 0U, 16U, 5U),
        f1Addr(0x02U, 0U, 0U, 32U + 1U, 16U, 6U),
        f1Addr(0x02U, 0U, 0U, 32U + 2U, 16U, 7U),
        f1Addr(0x02U, 0U, 0U, 32U + 3U, 16U, 8U),
        0x22U << 26U,
    });
    particleProg->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        swizDescWzyxSrc2(0x8U), swizDescWzyxSrc2(0x4U), swizDescWzyxSrc2(0x2U), swizDescWzyxSrc2(0x1U),
    });

    const auto makeDonor = [&](uint64_t subId, uint32_t idx, float viewTx) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
        plan.Composition.TemporalIdentity = {900U + idx, 0x9000U + idx, 0x9100U, 1U, 1U};
        plan.VertexShader.StateKey = 0x30B00001ULL;
        plan.FragmentShader.StateKey = 0x30B00002ULL;
        plan.VertexShader.TemporalProgram = dp4DonorProg;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = true;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::LessOrEqual;
        plan.VertexCount = 24U + idx;
        auto& f = plan.VertexShader.Uniforms.Floats;
        for (size_t r = 0U; r < 4U; ++r) f[r] = sceneProj[r];
        f[4U] = {1.0F, 0.0F, 0.0F, viewTx};
        f[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
        f[6U] = {0.0F, 0.0F, 1.0F, -200.0F};
        return plan;
    };

    const auto makeParticle = [&](uint64_t subId, uint32_t texAddr, float particleViewX, size_t quadCount) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
        plan.VertexShader.StateKey = 0x30B10001ULL;
        plan.FragmentShader.StateKey = 0x30B10002ULL;
        plan.VertexShader.TemporalProgram = particleProg;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = false;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::LessOrEqual;
        plan.State.Textures[0].Enabled = true;
        plan.State.Textures[0].PhysicalAddress = texAddr;
        plan.State.Textures[0].Width = 64U;
        plan.State.Textures[0].Height = 64U;
        struct PVert {
            float a0Idx;
            float pos[3];
        };
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = 0U;
        vb.ByteStride = sizeof(PVert);
        vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        vb.Bytes.resize(quadCount * 6U * sizeof(PVert));
        for (size_t p = 0U; p < quadCount; ++p) {
            for (size_t q = 0U; q < 6U; ++q) {
                PVert v{};
                v.a0Idx = 0.0F;
                v.pos[0] = (q % 2U == 0U) ? -0.5F : 0.5F;
                v.pos[1] = (q % 3U == 0U) ? -0.5F : 0.5F;
                v.pos[2] = 0.0F;
                std::memcpy(vb.Bytes.data() + (p * 6U + q) * sizeof(PVert), &v, sizeof(PVert));
            }
        }
        plan.VertexBindings.push_back(std::move(vb));
        plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
        plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
        plan.VertexCount = static_cast<uint32_t>(quadCount * 6U);
        auto& f = plan.VertexShader.Uniforms.Floats;
        for (size_t r = 0U; r < 4U; ++r) {
            f[r] = {sceneProj[r][3], sceneProj[r][2], sceneProj[r][1], sceneProj[r][0]};
        }
        f[4U] = {0.0F, 0.0F, 0.0F, 1.0F};
        f[32U] = {1.0F, 0.0F, 0.0F, particleViewX};
        f[33U] = {0.0F, 1.0F, 0.0F, 0.0F};
        f[34U] = {0.0F, 0.0F, 1.0F, -100.0F};
        return plan;
    };

    Sm3dlPicaVisualFrame prev, cur;
    prev.Sequence = 30101U;
    cur.Sequence = 30102U;
    prev.TopTransfer.InputPhysicalAddress = kTopColor;
    cur.TopTransfer.InputPhysicalAddress = kTopColor;
    prev.Draws.push_back(makeDonor(1U, 0U, 0.0F));
    prev.Draws.push_back(makeDonor(2U, 1U, 0.0F));
    // Previous-only particle batch (different quad count & texture -> unpaired; must NOT be re-inserted).
    prev.Draws.push_back(makeParticle(3U, 0x18100000U, 10.0F, 2U));
    cur.Draws.push_back(makeDonor(11U, 0U, 20.0F));
    cur.Draws.push_back(makeDonor(12U, 1U, 20.0F));
    // Current-only unpaired particle batch (must be camera-carried halfway back by -10.0 at alpha=0.5).
    cur.Draws.push_back(makeParticle(13U, 0x18200000U, 50.0F, 1U));

    Sm3dlPicaPreparedVisualTransition tr;
    tr.SetOptions({false, true});
    Sm3dlPicaVisualFrameViewSample sample;
    Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
            "Wave 30B: non-NW4C DP4 particle carry Prepare/Sample failed");
    Require(tr.PreviousIndexOf(2U) < 0,
            "Wave 30B: fluctuating-count particle batch must stay unpaired");
    Require(sample.Draws.size() == cur.Draws.size(),
            "Wave 30B: non-NW4C mode must keep current particle geometry without re-inserting previous-only particles");
    const auto& carried = sample.Draws[2U];
    Require(carried.BasePlan != nullptr && carried.BasePlan->VertexCount == 6U &&
                carried.VertexUniforms.has_value() &&
                std::fabs(carried.VertexUniforms->Floats[32U][3] - 40.0F) < 0.1F,
            "Wave 30B: non-NW4C unpaired particle batch must carry c32..c34 smoothly via DP4 camera");

    // Turning particle carry off must leave the unpaired particle batch untouched.
    SetSm3dlPicaVisualCarryParticlesOverride(0);
    Sm3dlPicaPreparedVisualTransition trOff;
    trOff.SetOptions({false, true});
    Sm3dlPicaVisualFrameViewSample sampleOff;
    Require(trOff.Prepare(prev, cur) && trOff.Sample(prev, cur, 0.5F, sampleOff),
            "Wave 30B: non-NW4C particle carry disabled Prepare/Sample failed");
    const auto& uncarried = sampleOff.Draws[2U];
    const float uncarriedX = uncarried.VertexUniforms.has_value()
                                 ? uncarried.VertexUniforms->Floats[32U][3]
                                 : uncarried.BasePlan->VertexShader.Uniforms.Floats[32U][3];
    Require(std::fabs(uncarriedX - 50.0F) < 1.0e-4F,
            "Wave 30B: disabling CarryParticles must leave non-NW4C unpaired particle batch uncarried");

    SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
    SetSm3dlPicaVisualCarryParticlesOverride(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
}

void TestWave43bMultiUnitPeriodicUvUnwrap() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    constexpr uint32_t kTopColor = 0x18660000U;
    const auto f1 = [](uint32_t op, uint32_t dst, uint32_t src1, uint32_t src2, uint32_t desc) -> uint32_t {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((src1 & 0x7FU) << 12U) |
               ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    const auto swizDesc = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    const auto makeUvProg = [&](uint32_t unit1Row) {
        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        prog->UsesWorldProjectionRows = false;
        prog->OutputSemantics[0] = {0U, 0U};
        prog->OutputSemantics[1] = {0U, 1U};
        prog->OutputSemantics[2] = {0U, 2U};
        prog->OutputSemantics[3] = {0U, 3U};
        prog->OutputSemantics[12] = {2U, 0U};
        prog->OutputSemantics[13] = {2U, 1U};
        prog->OutputSemantics[14] = {3U, 0U};
        prog->OutputSemantics[15] = {3U, 1U};
        prog->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1(0x02U, 0U, 32U + 0U, 0U, 1U),
            f1(0x02U, 0U, 32U + 1U, 0U, 2U),
            f1(0x02U, 0U, 32U + 2U, 0U, 3U),
            f1(0x02U, 0U, 32U + 3U, 0U, 4U),
            f1(0x00U, 2U, 32U + 10U, 1U, 0U),
            f1(0x00U, 3U, 32U + unit1Row, 2U, 0U),
            0x22U << 26U,
        });
        prog->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU),
            swizDesc(0x8U),
            swizDesc(0x4U),
            swizDesc(0x2U),
            swizDesc(0x1U),
        });
        return prog;
    };
    const auto makeDraw = [&](uint64_t subId, uint64_t vkey,
                              std::shared_ptr<Sm3dlPicaTemporalVertexProgram> prog,
                              float uScroll) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
        plan.VertexShader.StateKey = vkey;
        plan.FragmentShader.StateKey = 0x7100U + vkey;
        plan.VertexShader.TemporalProgram = std::move(prog);
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = true;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
        // Unit 0: 2D Repeat scrolling surface; Unit 1: Cube/Projection non-2D sampler.
        plan.State.Textures[0].Enabled = true;
        plan.State.Textures[0].Type = 0U;
        plan.State.Textures[0].WrapS = 2U;
        plan.State.Textures[0].WrapT = 2U;
        plan.State.Textures[0].Width = 128U;
        plan.State.Textures[0].Height = 128U;
        plan.State.Textures[0].PhysicalAddress = 0x18100000U;
        plan.State.Textures[1].Enabled = true;
        plan.State.Textures[1].Type = 1U;
        plan.State.Textures[1].WrapS = 0U;
        plan.State.Textures[1].WrapT = 0U;
        plan.State.Textures[1].Width = 64U;
        plan.State.Textures[1].Height = 64U;
        plan.State.Textures[1].PhysicalAddress = 0x18200000U;
        plan.VertexCount = 3U;
        struct Vert {
            float pos[3];
            float uv0[2];
            float uv1[2];
        };
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = 0U;
        vb.ByteStride = sizeof(Vert);
        vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        vb.Bytes.resize(3U * sizeof(Vert));
        const Vert verts[3] = {
            {{0.0F, 0.0F, -10.0F}, {0.0F, 0.0F}, {0.1F, 0.2F}},
            {{1.0F, 0.0F, -10.0F}, {1.0F, 0.0F}, {0.3F, 0.4F}},
            {{0.0F, 1.0F, -10.0F}, {0.0F, 1.0F}, {0.5F, 0.6F}},
        };
        std::memcpy(vb.Bytes.data(), verts, sizeof(verts));
        plan.VertexBindings.push_back(std::move(vb));
        plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
        plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
        plan.VertexAttributes.push_back({2U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 20U});
        auto& fl = plan.VertexShader.Uniforms.Floats;
        fl[0U] = {1.2F, 0.0F, 0.0F, 0.0F};
        fl[1U] = {0.0F, 2.0F, 0.0F, 0.0F};
        fl[2U] = {0.0F, 0.0F, -1.002F, -2.002F};
        fl[3U] = {0.0F, 0.0F, -1.0F, 0.0F};
        fl[10U] = {uScroll, 0.25F, 0.0F, 0.0F};
        fl[11U] = {0.10F, 0.20F, 0.0F, 0.0F};
        return plan;
    };

    // Case A: Independent c10 (2D Repeat unit 0) + non-2D unit 1 (c11) must unwrap 0.95 -> 0.05 to 1.00.
    {
        auto progIndep = makeUvProg(11U);
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43001U;
        cur.Sequence = 43002U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeDraw(1U, 9101U, progIndep, 0.95F));
        cur.Draws.push_back(makeDraw(11U, 9101U, progIndep, 0.05F));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: multi-unit 2D+non2D UV unwrap Prepare/Sample failed");
        const auto& dv = sample.Draws[0U];
        const float midU = dv.VertexUniforms.has_value()
                               ? dv.VertexUniforms->Floats[10U][0]
                               : dv.BasePlan->VertexShader.Uniforms.Floats[10U][0];
        const float wrapDist = std::fabs(midU - std::round(midU));
        Require(wrapDist < 0.02F,
                "Wave 43B: 2D Repeat unit 0 must unwrap across 0.95->0.05 even when unit 1 is non-2D");
    }

    // Case B: Shared c10 feeding BOTH 2D unit 0 and non-2D unit 1 must NOT unwrap (stays linear 0.50).
    {
        auto progShared = makeUvProg(10U);
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43003U;
        cur.Sequence = 43004U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeDraw(1U, 9102U, progShared, 0.95F));
        cur.Draws.push_back(makeDraw(11U, 9102U, progShared, 0.05F));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: shared 2D+non2D UV guard Prepare/Sample failed");
        const auto& dv = sample.Draws[0U];
        const float midU = dv.VertexUniforms.has_value()
                               ? dv.VertexUniforms->Floats[10U][0]
                               : dv.BasePlan->VertexShader.Uniforms.Floats[10U][0];
        Require(std::fabs(midU - 0.50F) < 0.02F,
                "Wave 43B: uniform shared with non-2D unit 1 must not unwrap");
    }

    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: Wave 43B multi-unit UV unwrap: ok");
}

void TestWave43bUberShaderCameraCutAndPureViewVoting() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    SetSm3dlPicaVisualCarryCameraRowsOverride(1);
    SetSm3dlPicaVisualCarryParticlesOverride(1);
    constexpr uint32_t kTopColor = 0x18670000U;
    const auto dp4 = [](uint32_t dest, uint32_t idxReg, uint32_t cRow, uint32_t src2) -> uint32_t {
        return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | ((idxReg & 0x3U) << 19U) |
               (((0x20U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
    };
    const auto ifu = [](uint32_t boolIdx, uint32_t elseOff, uint32_t elseCnt) -> uint32_t {
        return (0x27U << 26U) | ((boolIdx & 0xFU) << 22U) | ((elseOff & 0xFFFU) << 10U) |
               (elseCnt & 0xFFU);
    };

    // Unified uber shader with MOVA/indexed bone branch gated by b0=1, rigid c20..c22 at b0=0,
    // separate View (c4..c6), and Projection (c0..c3).
    auto uberProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    uberProg->UsesWorldProjectionRows = false;
    uberProg->UsesAddressRegister = true;
    uberProg->Hooks.Skeleton.EnableBooleanUniform = 0U;
    uberProg->OutputSemantics[0] = {0U, 0U};
    uberProg->OutputSemantics[1] = {0U, 1U};
    uberProg->OutputSemantics[2] = {0U, 2U};
    uberProg->OutputSemantics[3] = {0U, 3U};
    uberProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        ifu(0U, 4U, 3U),             // [0] if (b0) [1..3] else [4..6]
        dp4(0x11U, 1U, 20U, 0U),     // [1] indexed bone0
        dp4(0x11U, 1U, 21U, 0U),     // [2]
        dp4(0x11U, 1U, 22U, 0U),     // [3]
        dp4(0x11U, 0U, 20U, 0U),     // [4] rigid model c20..c22 -> r17
        dp4(0x11U, 0U, 21U, 0U),     // [5]
        dp4(0x11U, 0U, 22U, 0U),     // [6]
        dp4(0x12U, 0U, 4U, 0x11U),   // [7] pure View c4..c6 -> r18
        dp4(0x12U, 0U, 5U, 0x11U),   // [8]
        dp4(0x12U, 0U, 6U, 0x11U),   // [9]
        dp4(0U, 0U, 0U, 0x12U),      // [10] Projection c0..c3 -> o0
        dp4(0U, 0U, 1U, 0x12U),      // [11]
        dp4(0U, 0U, 2U, 0x12U),      // [12]
        dp4(0U, 0U, 3U, 0x12U),      // [13]
        0x22U << 26U,                // [14] END
    });

    const auto makeUberDraw = [&](uint64_t subId, uint64_t vkey, float yawRad, float eyeX,
                                  uint32_t boolMask, Sm3dlPicaCompositionLayer layer,
                                  bool blendEnabled, bool depthWrite, uint32_t vertCount = 12U) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = layer;
        plan.VertexShader.StateKey = vkey;
        plan.FragmentShader.StateKey = 0x7200U + vkey;
        plan.VertexShader.TemporalProgram = uberProg;
        plan.VertexShader.Uniforms.BooleanMask = boolMask;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Blend.Enabled = blendEnabled;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = depthWrite;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
        plan.VertexCount = vertCount;
        auto& fl = plan.VertexShader.Uniforms.Floats;
        fl[0U] = {1.2F, 0.0F, 0.0F, 0.0F};
        fl[1U] = {0.0F, 2.0F, 0.0F, 0.0F};
        fl[2U] = {0.0F, 0.0F, -1.002F, -2.002F};
        fl[3U] = {0.0F, 0.0F, -1.0F, 0.0F};
        const float c = std::cos(yawRad);
        const float s = std::sin(yawRad);
        fl[4U] = {c, 0.0F, s, -(c * eyeX)};
        fl[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
        fl[6U] = {-s, 0.0F, c, s * eyeX};
        fl[20U] = {1.0F, 0.0F, 0.0F, 0.0F};
        fl[21U] = {0.0F, 1.0F, 0.0F, 0.0F};
        fl[22U] = {0.0F, 0.0F, 1.0F, -40.0F};
        return plan;
    };

    // Case A: Unreachable-MOVA rigid uber draw (b0=0) detects camera cut; active-MOVA (b0=1) is excluded.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43101U;
        cur.Sequence = 43102U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeUberDraw(1U, 9201U, 0.0F, 0.0F, 0U,
                                          Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        cur.Draws.push_back(makeUberDraw(11U, 9201U, 1.4F, 120.0F, 0U,
                                         Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameSample sample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, stats, sample),
                "Wave 43B: unreachable-MOVA camera cut failed");
        Require(stats.CameraMatchedDraws == 1U && stats.CameraDiscontinuousDraws == 1U,
                "Wave 43B: rigid draw on unified uber shader must participate in camera-cut detection");
    }
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43103U;
        cur.Sequence = 43104U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeUberDraw(1U, 9202U, 0.0F, 0.0F, 1U,
                                          Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        cur.Draws.push_back(makeUberDraw(11U, 9202U, 1.4F, 120.0F, 1U,
                                         Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameSample sample;
        Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.5F, stats, sample),
                "Wave 43B: active-MOVA exclusion check failed");
        Require(stats.CameraMatchedDraws == 0U,
                "Wave 43B: active-MOVA skinned draw must remain excluded from camera-cut detection");
    }

    // Case B: Pure-View DP4 voting from TransparentWorld + CarrySkinned donors (separated Model+View+Proj).
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43105U;
        cur.Sequence = 43106U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        // Donor 0: TransparentWorld; Donor 1: Skinned (b0=1) with separated Model+View+Proj.
        prev.Draws.push_back(makeUberDraw(1U, 9210U, 0.0F, 0.0F, 0U,
                                          Sm3dlPicaCompositionLayer::TransparentWorld, true, false));
        prev.Draws.push_back(makeUberDraw(2U, 9211U, 0.0F, 0.0F, 1U,
                                          Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        cur.Draws.push_back(makeUberDraw(11U, 9210U, 0.0F, 20.0F, 0U,
                                         Sm3dlPicaCompositionLayer::TransparentWorld, true, false));
        cur.Draws.push_back(makeUberDraw(12U, 9211U, 0.0F, 20.0F, 1U,
                                         Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        // Unpaired transparent world draw that needs camera carry (no_cam must be 0).
        cur.Draws.push_back(makeUberDraw(13U, 9212U, 0.0F, 20.0F, 0U,
                                         Sm3dlPicaCompositionLayer::TransparentWorld, true, false, 18U));

        Sm3dlPicaPreparedVisualTransition tr;
        tr.SetOptions({false, true});
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: pure-View DP4 donor voting Prepare/Sample failed");
        const auto& carried = sample.Draws[2U];
        const float midViewTx = carried.VertexUniforms.has_value()
                                    ? carried.VertexUniforms->Floats[4U][3]
                                    : carried.BasePlan->VertexShader.Uniforms.Floats[4U][3];
        Require(std::fabs(midViewTx - (-10.0F)) < 0.1F,
                "Wave 43B: TransparentWorld + separated-Model CarrySkinned donors must vote pure View delta");
    }

    // Case C: Non-NW4C BlinkHistory skips transparent non-depth-writing particle while guarding opaque draw.
    {
        Sm3dlPicaVisualFrame f1, f2, f3;
        f1.Sequence = 43110U;
        f2.Sequence = 43111U;
        f3.Sequence = 43112U;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f2.TopTransfer.InputPhysicalAddress = kTopColor;
        f3.TopTransfer.InputPhysicalAddress = kTopColor;
        const auto addDonors = [&](Sm3dlPicaVisualFrame& f, uint64_t baseSub, float eyeX) {
            f.Draws.push_back(makeUberDraw(baseSub + 1U, 9220U, 0.0F, eyeX, 0U,
                                           Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
            f.Draws.push_back(makeUberDraw(baseSub + 2U, 9221U, 0.0F, eyeX, 0U,
                                           Sm3dlPicaCompositionLayer::OpaqueWorld, false, true));
        };
        addDonors(f1, 10U, 0.0F);
        f1.Draws.push_back(makeUberDraw(13U, 9222U, 0.0F, 0.0F, 0U,
                                        Sm3dlPicaCompositionLayer::TransparentWorld, true, false, 18U));
        f1.Draws.push_back(makeUberDraw(14U, 9223U, 0.0F, 0.0F, 0U,
                                        Sm3dlPicaCompositionLayer::OpaqueWorld, false, true, 24U));
        // F2: both transient draws vanish (BlinkHistory records both).
        addDonors(f2, 20U, 10.0F);
        // F3: both reappear with camera moved from eyeX=10 -> 30.
        addDonors(f3, 30U, 30.0F);
        f3.Draws.push_back(makeUberDraw(33U, 9222U, 0.0F, 30.0F, 0U,
                                        Sm3dlPicaCompositionLayer::TransparentWorld, true, false, 18U));
        f3.Draws.push_back(makeUberDraw(34U, 9223U, 0.0F, 30.0F, 0U,
                                        Sm3dlPicaCompositionLayer::OpaqueWorld, false, true, 24U));

        Sm3dlPicaPreparedVisualTransition tr;
        tr.SetOptions({false, true});
        Sm3dlPicaVisualFrameViewSample s12, s23;
        Require(tr.Prepare(f1, f2) && tr.Sample(f1, f2, 0.5F, s12),
                "Wave 43B: BlinkHistory F1->F2 failed");
        Require(tr.Prepare(f2, f3) && tr.Sample(f2, f3, 0.5F, s23),
                "Wave 43B: BlinkHistory F2->F3 failed");
        const auto viewTxOf = [](const Sm3dlPicaVisualDrawView& dv) {
            return dv.VertexUniforms.has_value()
                       ? dv.VertexUniforms->Floats[4U][3]
                       : dv.BasePlan->VertexShader.Uniforms.Floats[4U][3];
        };
        Require(std::fabs(viewTxOf(s23.Draws[2U]) - (-20.0F)) < 0.1F,
                "Wave 43B: transparent non-depth-writing particle must bypass BlinkHistory and camera-carry");
        Require(std::fabs(viewTxOf(s23.Draws[3U]) - (-30.0F)) < 0.1F,
                "Wave 43B: opaque depth-writing blinking draw must remain guarded by BlinkHistory");
    }

    SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
    SetSm3dlPicaVisualCarryParticlesOverride(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: Wave 43B uber camera-cut + pure-view + blink: ok");
}

void TestWave43bLowerScreenDynamicFlatUi() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    SetSm3dlPicaVisualWeakPairPolicy(1);
    constexpr uint32_t kLowerColor = 0x18550000U;
    constexpr uint32_t kTopColor = 0x18680000U;
    constexpr uint32_t kVertCount = 72U; // > 54U maxUniqueFontVerts!
    const auto makeUiBatch = [&](uint64_t subId, uint32_t vboAddr, uint32_t fbAddr, uint32_t fbH,
                                 float posShiftX, float uvShiftU) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Ui;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Ui;
        plan.VertexShader.StateKey = 0x9301U;
        plan.FragmentShader.StateKey = 0x9302U;
        plan.State.Framebuffer.ColorPhysicalAddress = fbAddr;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = fbH;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = static_cast<float>(fbH) * 0.5F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.Viewport.WidePlacement = 2U;
        plan.State.OutputMerger.ColorWriteMask = 0x0FU;
        plan.State.OutputMerger.Depth.TestEnabled = false;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Always;
        plan.State.Textures[0].Enabled = true;
        plan.State.Textures[0].Width = 256U;
        plan.State.Textures[0].Height = 256U;
        plan.State.Textures[0].PhysicalAddress = 0x18300000U;
        Sm3dlPicaVulkanTextureBinding tb{};
        tb.Slot = 0U;
        tb.State = plan.State.Textures[0];
        plan.Textures.push_back(tb);
        plan.VertexCount = kVertCount;

        struct UiVert {
            float x, y, z;
            float u, v;
        };
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = 0U;
        vb.SourcePhysicalAddress = vboAddr;
        vb.ByteStride = sizeof(UiVert);
        vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        vb.Bytes.resize(kVertCount * sizeof(UiVert));
        for (uint32_t i = 0U; i < kVertCount; ++i) {
            const uint32_t q = i / 6U;
            const uint32_t corner = i % 6U;
            const float dx = (corner == 1U || corner == 2U || corner == 4U) ? 8.0F : 0.0F;
            const float dy = (corner == 2U || corner == 4U || corner == 5U) ? 8.0F : 0.0F;
            UiVert v{40.0F + static_cast<float>(q) * 4.0F + dx + posShiftX,
                     60.0F + dy, 0.0F,
                     0.10F + uvShiftU + dx * 0.01F, 0.20F + dy * 0.01F};
            std::memcpy(vb.Bytes.data() + i * sizeof(UiVert), &v, sizeof(UiVert));
        }
        plan.State.VertexInput.PhysicalBaseAddress = vboAddr;
        plan.VertexBindings.push_back(std::move(vb));
        plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
        plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
        return plan;
    };
    const auto readVert0 = [](const Sm3dlPicaVisualFrameViewSample& sample, float& outX, float& outU) {
        const auto& dv = sample.Draws[0U];
        const auto bytes = (dv.HasVertexBindingOverrides && !dv.VertexBindings.empty())
                               ? dv.VertexBindings[0U].ResolvedBytes()
                               : dv.BasePlan->VertexBindings[0U].ResolvedBytes();
        std::memcpy(&outX, bytes.data() + 0U, sizeof(float));
        std::memcpy(&outU, bytes.data() + 12U, sizeof(float));
    };

    // Case A: 240x320 lower-screen 256x256 72-vert dynamic VBO with byte-identical UVs must interpolate.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43201U;
        cur.Sequence = 43202U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeUiBatch(1U, 0x20100000U, kLowerColor, 320U, 0.0F, 0.0F));
        cur.Draws.push_back(makeUiBatch(11U, 0x20200000U, kLowerColor, 320U, 4.0F, 0.0F));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: lower-screen 240x320 dynamic UI Prepare/Sample failed");
        float midX = 0.0F, midU = 0.0F;
        readVert0(sample, midX, midU);
        Require(std::fabs(midX - 42.0F) < 1.0e-3F && std::fabs(midU - 0.10F) < 1.0e-4F,
                "Wave 43B: 240x320 >54-vert position-only dynamic UI must interpolate smoothly at 60 FPS");
    }

    // Case B: Same 240x320 256x256 72-vert batch with UV/glyph change must NOT interpolate.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43203U;
        cur.Sequence = 43204U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeUiBatch(1U, 0x20100000U, kLowerColor, 320U, 0.0F, 0.0F));
        cur.Draws.push_back(makeUiBatch(11U, 0x20200000U, kLowerColor, 320U, 4.0F, 0.25F));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: lower-screen UV-swap guard Prepare/Sample failed");
        float midX = 0.0F, midU = 0.0F;
        readVert0(sample, midX, midU);
        Require(std::fabs(midX - 44.0F) < 1.0e-3F && std::fabs(midU - 0.35F) < 1.0e-4F,
                "Wave 43B: 240x320 font glyph UV swap must remain unblended");
    }

    // Case C: Upper-screen 240x400 256x256 72-vert dynamic font batch stays guarded by maxUniqueFontVerts.
    {
        Sm3dlPicaVisualFrame prev, cur;
        prev.Sequence = 43205U;
        cur.Sequence = 43206U;
        prev.TopTransfer.InputPhysicalAddress = kTopColor;
        cur.TopTransfer.InputPhysicalAddress = kTopColor;
        prev.Draws.push_back(makeUiBatch(1U, 0x20100000U, kTopColor, 400U, 0.0F, 0.0F));
        cur.Draws.push_back(makeUiBatch(11U, 0x20200000U, kTopColor, 400U, 4.0F, 0.0F));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Require(tr.Prepare(prev, cur) && tr.Sample(prev, cur, 0.5F, sample),
                "Wave 43B: upper-screen font cap Prepare/Sample failed");
        float midX = 0.0F, midU = 0.0F;
        readVert0(sample, midX, midU);
        Require(std::fabs(midX - 44.0F) < 1.0e-3F,
                "Wave 43B: upper-screen 240x400 >54-vert font batch must stay guarded by maxUniqueFontVerts");
    }

    SetSm3dlPicaVisualWeakPairPolicy(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: Wave 43B lower-screen dynamic UI: ok");
}

void TestWarmShaderStateMapPlanLookup() {
    Sm3dlPicaDrawSubmission base{};
    base.Id = 42U;
    base.State.Topology = Sm3dlPicaPrimitiveTopology::TriangleList;
    base.State.Framebuffer.Width = 240U;
    base.State.Framebuffer.Height = 400U;
    base.State.Viewport.HalfWidth = 120.0F;
    base.State.Viewport.HalfHeight = 200.0F;
    base.State.Viewport.ZBuffering = true;
    base.State.Viewport.DepthRange = -1.0F;
    base.State.Viewport.NearPlane = 0.0F;
    base.State.OutputMerger.ColorWriteMask = 0x0FU;
    base.State.VertexInput.VertexCount = 3U;
    base.State.VertexInput.AttributeCount = 1U;
    base.State.VertexInput.Attributes[0].Format = Sm3dlPicaVertexFormat::Float;
    base.State.VertexInput.Attributes[0].ComponentCount = 3U;
    base.State.VertexInput.Loaders[0].ComponentCount = 1U;
    base.State.VertexInput.Loaders[0].ByteStride = 12U;
    base.State.VertexInput.Loaders[0].Components[0] = 0U;
    base.State.ShaderInterface.InputRegisterByAttribute[0] = 0U;
    base.State.ShaderInterface.VertexMainOffset = 0U;
    base.State.ShaderInterface.OutputMask = 1U;
    base.Packet.VertexShader.ProgramWordCount = 2U;
    base.Packet.VertexShader.Program[0] = 0x88000000U; // END
    base.Packet.VertexShader.Program[1] = 0x88000000U;
    base.Packet.VertexShader.SwizzleWordCount = 1U;
    base.Packet.VertexShader.Swizzles[0] = 0U;
    base.Packet.Registers[0x004FU] = 1U;
    base.Packet.Registers[0x0050U] = 0x03020100U;
    base.Packet.Registers[0x02BAU] = 0U;
    base.Packet.Registers[0x02BDU] = 1U;
    base.Packet.Registers[0x00C0U] = 0x00000000U;
    for (uint16_t passBase : {uint16_t{0x00C8U}, uint16_t{0x00D0U}, uint16_t{0x00D8U},
                              uint16_t{0x00F0U}, uint16_t{0x00F8U}}) {
        base.Packet.Registers[passBase] = 0x000F000FU;
    }
    Sm3dlPicaResourceSnapshot vtxRes{};
    vtxRes.Kind = Sm3dlPicaResourceKind::VertexLoader;
    vtxRes.Slot = 0U;
    vtxRes.Bytes.resize(36U, 0U);
    base.Resources.push_back(std::move(vtxRes));

    // Seed baseline state keys with a cold build.
    Sm3dlPicaVulkanShaderSourceCache coldCache;
    coldCache.MinimalPlan = true;
    coldCache.SkipTemporalProgram = true;
    Sm3dlPicaVulkanDrawPlan coldPlan;
    std::string err;
    Require(BuildSm3dlPicaVulkanDrawPlan(base, coldPlan, &err, &coldCache),
            "warm shader state map test baseline plan failed: " + err);
    Require(coldPlan.VertexShader.StateKey != 0U && coldPlan.FragmentShader.StateKey != 0U,
            "baseline plan must compute non-zero vertex and fragment state keys");

    struct WarmFixture {
        Fast::Deko3d::ShaderStateMapCache StateMap;
        std::unordered_set<uint64_t> ReadyDkshKeys;
        uint64_t Calls = 0U;
    } fixture;

    const auto lookupFn = [](Fast::Deko3d::ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                             Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult& outResult,
                             void* userData) noexcept -> bool {
        auto* f = static_cast<WarmFixture*>(userData);
        ++f->Calls;
        uint64_t dkshKey = 0U;
        uint32_t usedBytes = 0U;
        uint8_t stageFlags = 0U;
        if (!f->StateMap.Find(stage, stateKey, dialectFlags, dkshKey, usedBytes, stageFlags)) {
            return false;
        }
        if (f->ReadyDkshKeys.count(dkshKey) == 0U) {
            return false;
        }
        outResult = {dkshKey, usedBytes, stageFlags};
        return true;
    };

    constexpr uint64_t kVertDksh = 0x1010101010101010ULL;
    constexpr uint64_t kFragV7Dksh = 0x7070707070707070ULL;
    constexpr uint64_t kFragV8Dksh = 0x8080808080808080ULL;
    constexpr uint32_t kVertUsed = 1664U;
    constexpr uint32_t kFragV7Used = 384U;
    constexpr uint32_t kFragV8Used = 320U;
    const uint16_t vtxDialect = coldPlan.VertexShader.DialectFlags;
    const uint16_t v7Dialect = Fast::Deko3d::kShaderDialectFastMath;
    const uint16_t v8Dialect =
        Fast::Deko3d::kShaderDialectFastMath | Fast::Deko3d::kShaderDialectFastMathV8;
    const uint8_t plainFlags = Fast::Deko3d::kShaderStageFlagPlainNoSideEffect;

    fixture.StateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, coldPlan.VertexShader.StateKey, vtxDialect,
                            kVertDksh, kVertUsed, 0U);
    fixture.StateMap.Insert(Fast::Deko3d::ShaderStage::Fragment, coldPlan.FragmentShader.StateKey, v7Dialect,
                            kFragV7Dksh, kFragV7Used, plainFlags);
    fixture.StateMap.Insert(Fast::Deko3d::ShaderStage::Fragment, coldPlan.FragmentShader.StateKey, v8Dialect,
                            kFragV8Dksh, kFragV8Used,
                            Fast::Deko3d::kShaderStageFlagNoDiscard | Fast::Deko3d::kShaderStageFlagNoImageStore);
    fixture.ReadyDkshKeys.insert(kVertDksh);
    fixture.ReadyDkshKeys.insert(kFragV7Dksh);
    fixture.ReadyDkshKeys.insert(kFragV8Dksh);

    // (a) Warm lookup hits both stages with 0 GLSL generation calls.
    {
        TevExpressions::ScopedThreadLocalFastMathDialect v7Scope(true, false);
        Sm3dlPicaVulkanShaderSourceCache warmCache;
        warmCache.MinimalPlan = true;
        warmCache.SkipTemporalProgram = true;
        warmCache.UberFragments = true;
        warmCache.WarmDkshLookup = lookupFn;
        warmCache.WarmDkshLookupUserData = &fixture;

        const uint64_t shgenBefore = GetSm3dlPicaShaderGenNanoseconds();
        auto sub = base;
        Sm3dlPicaVulkanDrawPlan warmPlan(Sm3dlPicaUninitializedTag{});
        Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, warmPlan, &err, &warmCache),
                "warm v7 draw plan failed: " + err);
        Require(GetSm3dlPicaShaderGenNanoseconds() == shgenBefore,
                "warm lookup hit must spend 0 ns in CPU GLSL generation");
        Require(warmCache.WarmDkshVertexHits == 1U && warmCache.WarmDkshFragmentHits == 1U &&
                    warmCache.VertexMisses == 0U && warmCache.FragmentMisses == 0U,
                "warm lookup hit counters mismatch");
        Require(warmPlan.VertexShader.PrewarmedDkshKey == kVertDksh &&
                    warmPlan.VertexShader.PrewarmedUsedUniformBytes == kVertUsed &&
                    warmPlan.ResolvedVertexShaderSource().empty() &&
                    warmPlan.VertexShader.SourceIdentity.Available(),
                "warm vertex stage did not skip GLSL generation cleanly");
        Require(warmPlan.FragmentShader.PrewarmedDkshKey == kFragV7Dksh &&
                    warmPlan.FragmentShader.PrewarmedUsedUniformBytes == kFragV7Used &&
                    warmPlan.FragmentShader.PrewarmedStageFlags == plainFlags &&
                    warmPlan.ResolvedFragmentShaderSource().empty() &&
                    warmPlan.FragmentShader.SourceIdentity.Available() &&
                    warmPlan.SharedUberFragmentShaderSource == nullptr,
                "warm fragment stage did not skip GLSL + uber generation cleanly");
    }

    // (b) Strict v7 vs v8 dialect isolation for identical PicaShaderStateKey.
    {
        TevExpressions::ScopedThreadLocalFastMathDialect v8Scope(true, true);
        Sm3dlPicaVulkanShaderSourceCache warmV8Cache;
        warmV8Cache.MinimalPlan = true;
        warmV8Cache.SkipTemporalProgram = true;
        warmV8Cache.WarmDkshLookup = lookupFn;
        warmV8Cache.WarmDkshLookupUserData = &fixture;

        const uint64_t shgenBefore = GetSm3dlPicaShaderGenNanoseconds();
        auto sub = base;
        Sm3dlPicaVulkanDrawPlan v8Plan(Sm3dlPicaUninitializedTag{});
        Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, v8Plan, &err, &warmV8Cache),
                "warm v8 draw plan failed: " + err);
        Require(GetSm3dlPicaShaderGenNanoseconds() == shgenBefore &&
                    v8Plan.FragmentShader.PrewarmedDkshKey == kFragV8Dksh &&
                    v8Plan.FragmentShader.PrewarmedUsedUniformBytes == kFragV8Used &&
                    v8Plan.FragmentShader.DialectFlags == v8Dialect &&
                    v8Plan.FragmentShader.PrewarmedDkshKey != kFragV7Dksh,
                "v8 warm lookup must never collide with v7");
    }

    // (c) Missing DKSH in pack safely falls back to full GLSL generation.
    {
        fixture.ReadyDkshKeys.erase(kFragV8Dksh);
        TevExpressions::ScopedThreadLocalFastMathDialect v8Scope(true, true);
        Sm3dlPicaVulkanShaderSourceCache fbCache;
        fbCache.MinimalPlan = true;
        fbCache.SkipTemporalProgram = true;
        fbCache.WarmDkshLookup = lookupFn;
        fbCache.WarmDkshLookupUserData = &fixture;

        auto sub = base;
        Sm3dlPicaVulkanDrawPlan fbPlan(Sm3dlPicaUninitializedTag{});
        Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, fbPlan, &err, &fbCache),
                "missing DKSH fallback plan failed: " + err);
        Require(fbPlan.VertexShader.PrewarmedDkshKey == kVertDksh &&
                    fbPlan.FragmentShader.PrewarmedDkshKey == 0U &&
                    !fbPlan.ResolvedFragmentShaderSource().empty() &&
                    fbCache.WarmDkshVertexHits == 1U && fbCache.WarmDkshFragmentHits == 0U &&
                    fbCache.FragmentMisses == 1U,
                "missing DKSH must seamlessly fall back to full GLSL generation");
    }

    // (d) Wave 25A: warm VS + warm PositionOnly VS skips BuildSm3dlPicaVertexShaderBlueprint
    //     when IsRuntimeVertexBoolSpecEnabled() is false (even when UsedBoolMask != 0),
    //     and still builds it when runtime bool-spec is explicitly enabled or PositionOnly misses.
    {
        auto boolSub = base;
        boolSub.Packet.VertexShader.ProgramWordCount = 3U;
        boolSub.Packet.VertexShader.Program[0] = 0x9C000800U; // IFU b0, dest=2, num=0
        boolSub.Packet.VertexShader.Program[1] = 0x84000000U; // NOP
        boolSub.Packet.VertexShader.Program[2] = 0x88000000U; // END

        Sm3dlPicaVulkanShaderSourceCache boolColdCache;
        boolColdCache.MinimalPlan = true;
        boolColdCache.SkipTemporalProgram = true;
        Sm3dlPicaVulkanDrawPlan boolColdPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(boolSub, boolColdPlan, &err, &boolColdCache),
                "Wave 25A bool-VS cold plan failed: " + err);
        Require(boolColdPlan.VertexShader.UsedBoolMask == 1U,
                "Wave 25A bool-VS fixture must set UsedBoolMask bit 0");

        constexpr uint64_t kBoolVertDksh = 0x2020202020202020ULL;
        constexpr uint64_t kBoolPosVertDksh = 0x2020202020202028ULL;
        const uint16_t boolVtxDialect = boolColdPlan.VertexShader.DialectFlags;
        const uint16_t boolPosDialect =
            static_cast<uint16_t>(boolVtxDialect | Fast::Deko3d::kShaderDialectPositionOnly);
        fixture.StateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, boolColdPlan.VertexShader.StateKey,
                                boolVtxDialect, kBoolVertDksh, kVertUsed, 0U);
        fixture.StateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, boolColdPlan.VertexShader.StateKey,
                                boolPosDialect, kBoolPosVertDksh, 96U, 0U);
        fixture.ReadyDkshKeys.insert(kBoolVertDksh);
        fixture.ReadyDkshKeys.insert(kBoolPosVertDksh);

        Require(!IsRuntimeVertexBoolSpecEnabled(),
                "Wave 25A: IsRuntimeVertexBoolSpecEnabled must default to false");

        TevExpressions::ScopedThreadLocalFastMathDialect v7Scope(true, false);
        // Warm generic + warm PositionOnly with bool-spec off -> Blueprint skipped (nullptr).
        {
            Sm3dlPicaVulkanShaderSourceCache cache;
            cache.MinimalPlan = true;
            cache.SkipTemporalProgram = true;
            cache.WarmDkshLookup = lookupFn;
            cache.WarmDkshLookupUserData = &fixture;
            auto sub = boolSub;
            Sm3dlPicaVulkanDrawPlan p(Sm3dlPicaUninitializedTag{});
            Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, p, &err, &cache), err);
            Require(p.VertexShader.PrewarmedDkshKey == kBoolVertDksh &&
                        p.VertexShader.PositionOnlyPrewarmedDkshKey == kBoolPosVertDksh &&
                        p.VertexShader.UsedBoolMask == 1U &&
                        p.VertexShader.Blueprint == nullptr,
                    "Wave 25A: warm VS + warm PositionOnly must skip blueprint when bool-spec is off");
        }
        // Explicit opt-in EnableRuntimeVertexBoolSpec = true -> Blueprint built for UsedBoolMask != 0.
        {
            const StarboardCtr::TitleHooks savedHooks = StarboardCtr::GetTitleHooks();
            StarboardCtr::TitleHooks enabledHooks = savedHooks;
            enabledHooks.EnableRuntimeVertexBoolSpec = true;
            StarboardCtr::SetTitleHooks(enabledHooks);
            Sm3dlPicaVulkanShaderSourceCache cache;
            cache.MinimalPlan = true;
            cache.SkipTemporalProgram = true;
            cache.WarmDkshLookup = lookupFn;
            cache.WarmDkshLookupUserData = &fixture;
            auto sub = boolSub;
            Sm3dlPicaVulkanDrawPlan p(Sm3dlPicaUninitializedTag{});
            const bool ok = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, p, &err, &cache);
            StarboardCtr::SetTitleHooks(savedHooks);
            Require(ok, err);
            Require(p.VertexShader.PrewarmedDkshKey == kBoolVertDksh &&
                        p.VertexShader.PositionOnlyPrewarmedDkshKey == kBoolPosVertDksh &&
                        p.VertexShader.Blueprint != nullptr,
                    "Wave 25A: opt-in runtime bool-spec must still build blueprint when UsedBoolMask != 0");
        }
        // Missing warm PositionOnly (legacy pack / first run) -> Blueprint still built to check pack.
        {
            fixture.ReadyDkshKeys.erase(kBoolPosVertDksh);
            Sm3dlPicaVulkanShaderSourceCache cache;
            cache.MinimalPlan = true;
            cache.SkipTemporalProgram = true;
            cache.WarmDkshLookup = lookupFn;
            cache.WarmDkshLookupUserData = &fixture;
            auto sub = boolSub;
            Sm3dlPicaVulkanDrawPlan p(Sm3dlPicaUninitializedTag{});
            Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sub, p, &err, &cache), err);
            Require(p.VertexShader.PrewarmedDkshKey == kBoolVertDksh &&
                        p.VertexShader.PositionOnlyPrewarmedDkshKey == 0U &&
                        p.VertexShader.Blueprint != nullptr,
                    "Wave 25A: missing warm PositionOnly must still build blueprint so pack lookup can run");
        }
    }

    // Wave 31B + Cause A: End-to-end BuildSm3dlPicaVulkanDrawPlan PrimaryColor.a provenance
    // (skipped when alpha test is off; Unmapped on base with dynamic alpha test;
    //  InputTimesUniform when semantic 11 mapped + MUL o1, c7, v0 + dynamic alpha test).
    {
        Require(coldPlan.VertexShader.PrimaryColorAlphaProvenance.Kind ==
                    Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unknown,
                "Cause A: base plan with alpha test disabled must skip PrimaryColor.a provenance");
        Sm3dlPicaDrawSubmission unmappedSub = base;
        unmappedSub.Packet.Registers[0x104U] = 0x00008061U; // Dynamic alpha test (GreaterThan, ref 0x80)
        Sm3dlPicaVulkanShaderSourceCache unmappedCache;
        unmappedCache.MinimalPlan = true;
        unmappedCache.SkipTemporalProgram = true;
        Sm3dlPicaVulkanDrawPlan unmappedPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(unmappedSub, unmappedPlan, &err, &unmappedCache), err);
        Require(unmappedPlan.VertexShader.PrimaryColorAlphaProvenance.Kind ==
                    Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Unmapped,
                "Wave 31B: dynamic alpha-test plan with unmapped semantic 11 must report Unmapped provenance");
        Sm3dlPicaDrawSubmission mulSub = base;
        mulSub.State.ShaderInterface.OutputMask = 0x3U;
        mulSub.Packet.Registers[0x04FU] = 1U;
        mulSub.Packet.Registers[0x050U] = 0x03020100U;
        mulSub.Packet.Registers[0x051U] = 0x0B0A0908U; // o1 = primary color RGBA (semantic 8..11)
        mulSub.Packet.Registers[0x104U] = 0x00008061U; // Dynamic alpha test (GreaterThan, ref 0x80)
        mulSub.Packet.Registers[0x2BDU] = 0x3U;
        // MOV o0, v0; MUL o1, c7, v0; END with identity xyzw swizzle descriptor
        mulSub.Packet.VertexShader.Swizzles[0] =
            0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        mulSub.Packet.VertexShader.Program[0] = (0x13U << 26U) | (0U << 21U) | (0U << 12U) | 0U;
        mulSub.Packet.VertexShader.Program[1] =
            (0x08U << 26U) | (1U << 21U) | ((32U + 7U) << 12U) | (0U << 7U) | 0U;
        mulSub.Packet.VertexShader.Program[2] = 0x22U << 26U;
        mulSub.Packet.VertexShader.ProgramWordCount = 3U;
        Sm3dlPicaVulkanShaderSourceCache provCache;
        provCache.MinimalPlan = true;
        provCache.SkipTemporalProgram = true;
        Sm3dlPicaVulkanDrawPlan mulPlan1;
        Sm3dlPicaVulkanDrawPlan mulPlan2;
        Require(BuildSm3dlPicaVulkanDrawPlan(mulSub, mulPlan1, &err, &provCache), err);
        Require(BuildSm3dlPicaVulkanDrawPlan(mulSub, mulPlan2, &err, &provCache), err);
        const auto& prov1 = mulPlan1.VertexShader.PrimaryColorAlphaProvenance;
        const auto& prov2 = mulPlan2.VertexShader.PrimaryColorAlphaProvenance;
        Require(prov1.Kind == Fast::Renderer3ds::PicaPrimaryColorAlphaKind::InputTimesUniform &&
                    prov1.InputReg == 0U && prov1.InputComp == 3U &&
                    prov1.UniformRow == 7U && prov1.UniformComp == 3U &&
                    prov1 == prov2,
                "Wave 31B: plan provenance must report InputTimesUniform(0,3, 7,3) on miss and cache hit");
    }
}

} // namespace

int main(int argc, char** argv) {
    // The live code alone: the shipped defaults, before the reference's switches below.
    if (argc > 1 && std::string_view(argv[1]) == "--prepare-bench") return PrepareBench(argc, argv);
    // The frozen sampler knows no lead; half lead is the default since 2026-11-29.
    setenv("SM3DL_FPS60_LEAD", "0", 1);
    // The reference sampler is the algorithm as it was before pairs made by
    // order got their own rule (camera rows only, WeakPairPolicy in
    // sm3dl_native_pica_visual_frame.cpp): compare with that rule off.
    setenv("SM3DL_INTERP_WEAK_PAIRS", "0", 1);
    // Nor does it know the last pairing pass for draws left without a partner
    // (B48, on by default since the course sweeps sw84on/sw84off).
    setenv("SM3DL_INTERP_PLACE_FINAL", "0", 1);
    // Nor the carry of unpaired draws with the camera rows or per particle (B48, on by default since 2026-12-08).
    setenv("SM3DL_INTERP_CARRY_ROWS", "0", 1);
    setenv("SM3DL_INTERP_CARRY_PARTICLES", "0", 1);
    // Nor rigid matrix SLERP (including per-bone CMB fallback when factored motion fails).
    setenv("SM3DL_INTERP_RIGID", "0", 1);
    if (argc > 1 && std::string_view(argv[1]) == "--bench") {
        const size_t frames = argc > 2 ? static_cast<size_t>(std::strtoul(argv[2], nullptr, 10)) : 300U;
        Bench(200, frames);
        Bench(400, frames);
        return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--threads") {
        std::vector<std::thread> threads;
        std::vector<Coverage> coverages(4);
        for (size_t t = 0; t < coverages.size(); ++t) {
            threads.emplace_back([t, &coverages] {
                for (uint64_t seed = 1 + t; seed <= 12U; seed += 4U)
                    RunEquivalence(1000U + seed, 40, 60 + 40 * seed, seed % 2 == 0, coverages[t], true);
            });
        }
        for (auto& thread : threads) thread.join();
        uint64_t samples = 0;
        for (const auto& coverage : coverages) samples += coverage.Samples;
        std::printf("threads %zu samples %llu\n", coverages.size(), (unsigned long long)samples);
        std::puts("sm3dl_native_pica_visual_frame_equivalence_tests --threads: ok");
        return 0;
    }
    const size_t scale = argc > 1 ? static_cast<size_t>(std::strtoul(argv[1], nullptr, 10)) : 1U;
    Coverage coverage;
    size_t frames = 0;
    // Scale 0: a quick run (8 shorter sequences) for the sanitizers.
    const uint64_t seeds = scale == 0 ? 8U : 24U * scale;
    for (uint64_t seed = 1; seed <= seeds; ++seed) {
        Rng pick(seed * 7919U);
        const size_t draws = seed % 6 == 0 ? 1 + pick.Below(12) : 40 + pick.Below(380);
        const size_t count = scale == 0 ? 30 + pick.Below(20) : 60 + pick.Below(60);
        RunEquivalence(seed, count, draws, seed % 3 != 0, coverage);
        frames += count;
    }
    std::printf("frames %zu transitions %llu samples %llu matched %llu (strict unique %llu, strict ordinal %llu, "
                "structural %llu, pipeline %llu) ambiguous %llu unmatched %llu interpolated %llu per-vertex %llu "
                "per-instance %llu carried %llu camera %llu\n",
                frames, (unsigned long long)coverage.Transitions, (unsigned long long)coverage.Samples,
                (unsigned long long)coverage.Matched, (unsigned long long)coverage.StrictUnique,
                (unsigned long long)coverage.StrictOrdinal, (unsigned long long)coverage.Structural,
                (unsigned long long)coverage.Pipeline, (unsigned long long)coverage.Ambiguous,
                (unsigned long long)coverage.Unmatched, (unsigned long long)coverage.Interpolated,
                (unsigned long long)coverage.PerVertex, (unsigned long long)coverage.PerInstance,
                (unsigned long long)coverage.Carried, (unsigned long long)coverage.Camera);
    Require(coverage.StrictUnique && coverage.StrictOrdinal && coverage.Structural && coverage.Pipeline &&
                coverage.Ambiguous && coverage.PerVertex && coverage.PerInstance && coverage.Carried,
            "a matching or sampling path was never exercised");
    TestSyntheticLightingRevisionMemo();
    TestNonNw4cFlatOrthoUvGuard();
    TestNonNw4cCameraCutDetection();
    TestNonNw4cParticleCameraCarry();
    TestWave43bMultiUnitPeriodicUvUnwrap();
    TestWave43bUberShaderCameraCutAndPureViewVoting();
    TestWave43bLowerScreenDynamicFlatUi();
    TestWarmShaderStateMapPlanLookup();
    // Wave 31B: Camera-row memoization bit-exact equivalence across shared-camera
    // and mid-frame camera-switch draws (both NW4C 0x56..0x5C and non-NW4C DP4 rigid view).
    {
        const auto runCameraMemoCheck = [](bool nw4cMode) {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(nw4cMode);
            constexpr uint32_t kTopColor = 0x18650000U;
            const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                                   uint32_t desc) -> uint32_t {
                return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                       ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
            };
            const auto swizDesc = [](uint32_t mask) -> uint32_t {
                return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
            };

            auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            prog->UsesWorldProjectionRows = nw4cMode;
            prog->OutputSemantics[0] = {0U, 0U};
            prog->OutputSemantics[1] = {0U, 1U};
            prog->OutputSemantics[2] = {0U, 2U};
            prog->OutputSemantics[3] = {0U, 3U};
            if (nw4cMode) {
                prog->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                    f1Addr(0x02U, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                    f1Addr(0x02U, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                    f1Addr(0x02U, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                    f1Addr(0x02U, 0U, 0U, 32U + 0x56U, 16U, 1U),
                    f1Addr(0x02U, 0U, 0U, 32U + 0x57U, 16U, 2U),
                    f1Addr(0x02U, 0U, 0U, 32U + 0x58U, 16U, 3U),
                    f1Addr(0x02U, 0U, 0U, 32U + 0x59U, 16U, 4U),
                    0x22U << 26U,
                });
            } else {
                prog->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                    f1Addr(0x02U, 16U, 0U, 32U + 4U, 0U, 1U),
                    f1Addr(0x02U, 16U, 0U, 32U + 5U, 0U, 2U),
                    f1Addr(0x02U, 16U, 0U, 32U + 6U, 0U, 3U),
                    f1Addr(0x02U, 0U, 0U, 32U + 0U, 16U, 1U),
                    f1Addr(0x02U, 0U, 0U, 32U + 1U, 16U, 2U),
                    f1Addr(0x02U, 0U, 0U, 32U + 2U, 16U, 3U),
                    f1Addr(0x02U, 0U, 0U, 32U + 3U, 16U, 4U),
                    0x22U << 26U,
                });
            }
            prog->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });

            const auto makeDraw = [&](uint64_t subId, uint32_t objId, float yawRad, float tx, float extraModelX) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                plan.Composition.TemporalIdentity = {700U + objId, 0x7000U + objId, 0x7100U, 1U, 1U};
                plan.VertexShader.StateKey = nw4cMode ? 0x31B00001ULL : 0x31B00011ULL;
                plan.FragmentShader.StateKey = 0x31B00002ULL;
                plan.VertexShader.TemporalProgram = prog;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = 36U;
                auto& fl = plan.VertexShader.Uniforms.Floats;
                const float c = std::cos(yawRad);
                const float s = std::sin(yawRad);
                const size_t projBase = nw4cMode ? size_t{0x56U} : size_t{0U};
                const size_t viewBase = nw4cMode ? size_t{0x5AU} : size_t{4U};
                fl[projBase + 0U] = {0.0F, 2.4142136F, 0.0F, 0.0F};
                fl[projBase + 1U] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
                fl[projBase + 2U] = {0.0F, 0.0F, -1.001001F, -10.01001F};
                fl[projBase + 3U] = {0.0F, 0.0F, -1.0F, 0.0F};
                fl[viewBase + 0U] = {c, 0.0F, s, tx};
                fl[viewBase + 1U] = {0.0F, 1.0F, 0.0F, -2.5F};
                fl[viewBase + 2U] = {-s, 0.0F, c, -18.0F};
                fl[12U] = {1.0F, 0.0F, 0.0F, extraModelX};
                return plan;
            };

            Sm3dlPicaVisualFrame prev, cur;
            prev.Sequence = 1001U;
            cur.Sequence = 1002U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            // Draws 0..3: camera-only draws sharing camera A.
            // Draws 4..5: full-uniform draws (extraModelX changes) sharing camera A.
            // Draws 6..7: camera-only draws using a distinct camera B mid-frame.
            for (uint32_t i = 0U; i < 8U; ++i) {
                const bool camB = i >= 6U;
                const bool extraMoves = (i == 4U || i == 5U);
                const float prevYaw = camB ? 0.35F : 0.10F;
                const float curYaw = camB ? 0.41F : 0.16F;
                const float prevTx = camB ? 5.0F : 1.0F;
                const float curTx = camB ? 5.6F : 1.8F;
                prev.Draws.push_back(makeDraw(1U + i, i, prevYaw, prevTx, 10.0F + static_cast<float>(i)));
                cur.Draws.push_back(makeDraw(101U + i, i, curYaw, curTx,
                                             10.0F + static_cast<float>(i) + (extraMoves ? 0.75F : 0.0F)));
            }

            Sm3dlPicaVisualTransitionStats multiStats;
            Sm3dlPicaVisualFrameSample multiSample;
            Require(AnalyzeAndSampleSm3dlPicaVisualFrame(prev, cur, 0.375F, multiStats, multiSample),
                    "camera-row memo multi-draw sample failed");
            Require(multiSample.Draws.size() == 8U, "expected 8 sampled draws");

            // Compare every draw bit-for-bit against sampling that draw in isolation (cold memo).
            for (size_t i = 0U; i < 8U; ++i) {
                Sm3dlPicaVisualFrame singlePrev, singleCur;
                singlePrev.Sequence = prev.Sequence;
                singleCur.Sequence = cur.Sequence;
                singlePrev.TopTransfer = prev.TopTransfer;
                singleCur.TopTransfer = cur.TopTransfer;
                singlePrev.Draws.push_back(prev.Draws[i]);
                singleCur.Draws.push_back(cur.Draws[i]);

                Sm3dlPicaVisualTransitionStats singleStats;
                Sm3dlPicaVisualFrameSample singleSample;
                Require(AnalyzeAndSampleSm3dlPicaVisualFrame(singlePrev, singleCur, 0.375F, singleStats, singleSample),
                        "camera-row memo single-draw sample failed");
                Require(singleSample.Draws.size() == 1U, "expected 1 isolated draw");
                if (std::memcmp(multiSample.Draws[i].VertexShader.Uniforms.Floats.data(),
                                singleSample.Draws[0].VertexShader.Uniforms.Floats.data(),
                                sizeof(multiSample.Draws[i].VertexShader.Uniforms.Floats)) != 0) {
                    size_t diffRow = 999U;
                    for (size_t r = 0U; r < 96U; ++r) {
                        if (std::memcmp(multiSample.Draws[i].VertexShader.Uniforms.Floats[r].data(),
                                        singleSample.Draws[0].VertexShader.Uniforms.Floats[r].data(), 16U) != 0) {
                            diffRow = r;
                            break;
                        }
                    }
                    std::fprintf(stderr, "camMemo diff nw4c=%d draw=%zu row=%zu m=(%g,%g,%g,%g) s=(%g,%g,%g,%g)\n",
                                 nw4cMode ? 1 : 0, i, diffRow,
                                 multiSample.Draws[i].VertexShader.Uniforms.Floats[diffRow][0],
                                 multiSample.Draws[i].VertexShader.Uniforms.Floats[diffRow][1],
                                 multiSample.Draws[i].VertexShader.Uniforms.Floats[diffRow][2],
                                 multiSample.Draws[i].VertexShader.Uniforms.Floats[diffRow][3],
                                 singleSample.Draws[0].VertexShader.Uniforms.Floats[diffRow][0],
                                 singleSample.Draws[0].VertexShader.Uniforms.Floats[diffRow][1],
                                 singleSample.Draws[0].VertexShader.Uniforms.Floats[diffRow][2],
                                 singleSample.Draws[0].VertexShader.Uniforms.Floats[diffRow][3]);
                    Fail("camera-row memoized output must be bit-identical to unmemoized single-draw output");
                }
            }
        };
        runCameraMemoCheck(true);
        runCameraMemoCheck(false);
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: Wave 31B camera-row memo: ok");
    }
    // Wave 32B: Sparse unchanged vertex-uniform page skip (VerbatimPages) across
    // multi-frame recycled view buffers, verified with VerifyVerbatimSkip ON and
    // compared bit-for-bit against cold single-shot sampling.
    {
        SetSm3dlPicaVisualVerifyVerbatimSkip(true);
        auto runVerbatimSkipCheck = [](bool nw4cMode) {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(nw4cMode);
            SetSm3dlPicaVisualWeakPairPolicy(1);
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            prog->UsesWorldProjectionRows = nw4cMode;
            prog->Hooks.Transform.ProjectionFirstUniform = nw4cMode ? 0x56U : 0U;
            prog->Hooks.Transform.ViewFirstUniform = nw4cMode ? 0x5AU : 4U;
            prog->Hooks.Transform.ModelFirstUniform = nw4cMode ? 3U : 8U;
            prog->Hooks.Transform.ProjectionRowCount = 4U;
            prog->Hooks.Transform.ViewRowCount = 3U;
            prog->Hooks.Transform.ModelRowCount = 3U;

            auto makeFrame = [&](uint64_t seq, float yaw, float tx, float dynVal,
                                 bool flipPage5, bool includeDraw2) {
                Sm3dlPicaVisualFrame f;
                f.Sequence = seq;
                f.Serial = NextSm3dlPicaVisualFrameSerial();
                f.TopTransfer.InputPhysicalAddress = kTopColor;
                const Rows view = Rotation(yaw, tx, 2.0F, -100.0F, 1);
                const auto makeDraw = [&](uint32_t subId, uint64_t vKey, bool moveModel,
                                          bool weakParticle) {
                    Sm3dlPicaVulkanDrawPlan plan;
                    plan.SubmissionId = subId;
                    plan.VertexShader.StateKey = vKey;
                    plan.FragmentShader.StateKey = 0x2200U + vKey;
                    plan.VertexShader.TemporalProgram = prog;
                    plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                    plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                    plan.State.Framebuffer.Width = 240U;
                    plan.State.Framebuffer.Height = 400U;
                    plan.State.Viewport.HalfWidth = 120.0F;
                    plan.State.Viewport.HalfHeight = 200.0F;
                    plan.State.Viewport.DepthRange = 1.0F;
                    plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                    plan.State.OutputMerger.Depth.TestEnabled = true;
                    plan.State.OutputMerger.Depth.WriteEnabled = !weakParticle;
                    plan.VertexCount = 12U;
                    auto& fl = plan.VertexShader.Uniforms.Floats;
                    // Populate pages 2..15 with steady material/lighting rows.
                    for (size_t r = 8U; r < 64U; ++r) {
                        fl[r] = {static_cast<float>(r) * 0.25F, static_cast<float>(vKey), 0.5F, 1.0F};
                    }
                    if (flipPage5) {
                        fl[20] = {9.0F, 8.0F, 7.0F, 6.0F};
                    }
                    // Non-continuous tail rows (pages 22..23) change every frame; must never be skipped.
                    fl[0x59U] = {static_cast<float>(seq), 0.0F, 0.0F, 1.0F};
                    fl[0x5DU] = {static_cast<float>(seq) * 2.0F, 1.0F, 2.0F, 3.0F};
                    if (nw4cMode) {
                        fl[0x56U] = {1.5F, 0.0F, 0.0F, 0.0F};
                        fl[0x57U] = {0.0F, 2.0F, 0.0F, 0.0F};
                        fl[0x58U] = {0.0F, 0.0F, -1.01F, -0.2F};
                        fl[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                        Put(plan, 0x5AU, view);
                        // Rigid matrix at rows 3..5 straddles page 0 (row 3) and page 1 (rows 4..5)!
                        Put(plan, 3U, Rotation(moveModel ? yaw * 0.5F : 0.1F,
                                               moveModel ? dynVal : 1.0F, 0.0F, 0.0F, 2));
                    } else {
                        fl[0] = {1.5F, 0.0F, 0.0F, 0.0F};
                        fl[1] = {0.0F, 2.0F, 0.0F, 0.0F};
                        fl[2] = {0.0F, 0.0F, -1.01F, -0.2F};
                        fl[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                        Put(plan, 4U, view);
                        Put(plan, 8U, Rotation(moveModel ? yaw * 0.5F : 0.1F,
                                               moveModel ? dynVal : 1.0F, 0.0F, 0.0F, 2));
                    }
                    uint32_t nz = 0U;
                    static const std::array<std::array<float, 4>, 4> zPage{};
                    for (size_t p = 0U; p < 24U; ++p) {
                        if (std::memcmp(&fl[p * 4U], zPage.data(), sizeof(zPage)) != 0) {
                            nz |= uint32_t{1U} << p;
                        }
                    }
                    plan.VertexFloatUniformNonZeroPageMask = nz;
                    plan.DeferredMetaValid.Value = true;
                    return plan;
                };
                // Draw 0: full-blend with straddling rigid matrix c3..c5 (pages 0..1).
                f.Draws.push_back(makeDraw(1U, 10U, true, false));
                // Draw 1: full-blend static world mesh (only camera moves; pages 2..15 static).
                f.Draws.push_back(makeDraw(2U, 20U, false, false));
                if (includeDraw2) {
                    f.Draws.push_back(makeDraw(3U, 30U, false, true));
                }
                return f;
            };

            std::vector<Sm3dlPicaVisualFrame> seq;
            seq.push_back(makeFrame(1U, 0.10F, 1.0F, 10.0F, false, true));
            seq.push_back(makeFrame(2U, 0.15F, 1.5F, 10.5F, false, true));
            seq.push_back(makeFrame(3U, 0.20F, 2.0F, 11.0F, true, false));  // page 5 changes, draw 2 disappears
            seq.push_back(makeFrame(4U, 0.25F, 2.5F, 11.5F, true, true));   // draw 2 returns

            Sm3dlPicaPreparedVisualTransition reusedTrans;
            Sm3dlPicaVisualFrameViewSample reusedView;
            bool sawVerbatimPopulated = false;
            const std::array<float, 3> alphas{0.0F, 0.5F, 1.0F};
            for (size_t idx = 1U; idx < seq.size(); ++idx) {
                Require(reusedTrans.Prepare(seq[idx - 1U], seq[idx]),
                        "verbatim skip transition prepare failed");
                for (const float alpha : alphas) {
                    Require(reusedTrans.Sample(seq[idx - 1U], seq[idx], alpha, reusedView),
                            "verbatim skip reused sample failed");
                    // Compare bit-for-bit against a brand-new cold view sample.
                    Sm3dlPicaVisualFrameViewSample coldView;
                    Require(reusedTrans.Sample(seq[idx - 1U], seq[idx], alpha, coldView),
                            "verbatim skip cold sample failed");
                    CompareSamples(reusedView, coldView,
                                   "verbatim skip nw4c=" + std::to_string(nw4cMode ? 1 : 0) +
                                       " step=" + std::to_string(idx) +
                                       " alpha=" + std::to_string(alpha));
                    for (const auto& dv : reusedView.Draws) {
                        if (dv.VertexUniforms.has_value() && dv.VerbatimSerial != 0U &&
                            (dv.VerbatimPages & 0x0000FFFCU) != 0U) {
                            sawVerbatimPopulated = true;
                        }
                        // Pages 22..23 must NEVER appear in VerbatimPages.
                        Require((dv.VerbatimPages & ~0x003FFFFFU) == 0U,
                                "VerbatimPages must never include non-continuous pages 22..23");
                    }
                }
            }
            Require(sawVerbatimPopulated,
                    "VerbatimPages must populate unchanged pages 2..15 across recycled samples");
        };
        runVerbatimSkipCheck(true);
        runVerbatimSkipCheck(false);
        SetSm3dlPicaVisualVerifyVerbatimSkip(false);
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: Wave 32B verbatim page skip: ok");
    }
    std::puts("sm3dl_native_pica_visual_frame_equivalence_tests: ok");
    return 0;
}
