#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_vulkan_plan.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/renderer3ds/pica_camera_temporal_policy.h"
#include "sm3dl_native_pica_affine_layout.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include <limits>
#include <unordered_set>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string_view>

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_vulkan_plan_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

void WriteFloat(std::vector<uint8_t>& bytes, size_t offset, float value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

float ReadFloat(std::span<const uint8_t> bytes, size_t offset) {
    float value = 0.0F;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

uint64_t HashBytes(std::span<const uint8_t> bytes) {
    const uint64_t hash = Sm3dlNativeGame::HashSm3dlPicaSnapshot(bytes);
    return hash == 0U ? 1U : hash;
}

void TestFactoredCmbUniformInterpolation() {
    using namespace Sm3dlNativeGame;
    using Rows = std::array<std::array<float,4>,3>;
    const Rows identity{{{1,0,0,0},{0,1,0,0},{0,0,1,0}}};
    const Rows turn{{{-1,0,0,200},{0,-1,0,40},{0,0,1,12}}};
    const auto put = [](auto& plan, size_t first, const Rows& rows) {
        for (size_t i=0; i<3; ++i) plan.VertexShader.Uniforms.Floats[first+i]=rows[i];
    };
    const auto make = [&] {
        Sm3dlPicaVulkanDrawPlan plan;
        auto program = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        // Exercise the consumer with the adapter's typed contract. Actual
        // SHBIN -> generator recognition is covered by the frontend suite.
        program->AffineLayout = kSm3dlCmbAffineLayout;
        plan.VertexShader.TemporalProgram = program;
        plan.VertexShader.StateKey = 17;
        plan.VertexShader.Uniforms.BooleanMask = 4;
        plan.VertexShader.Uniforms.Floats[93] = {0,1,2,3};
        plan.VertexShader.Uniforms.Floats[95] = {3,4,5,32};
        plan.VertexCount = 10;
        plan.VertexAttributes.push_back({6,0,Sm3dlPicaVertexFormat::UnsignedByte,1,0});
        Sm3dlPicaVulkanVertexBinding binding;
        binding.ByteStride = 1;
        for (uint8_t i=0;i<10;++i) binding.Bytes.push_back(i);
        plan.VertexBindings.push_back(binding);
        put(plan,4,identity);
        for (size_t i=0;i<10;++i) put(plan,20+3*i,identity);
        return plan;
    };
    const auto sample = [&](const auto& a, const auto& b, float alpha) {
        Sm3dlPicaVulkanDrawPlan out;
        Require(InterpolateSm3dlPicaVisualDraw(a,b,alpha,out),"factored draws incompatible");
        return out.VertexShader.Uniforms.Floats;
    };
    const auto near = [](float a,float b) { return std::abs(a-b)<0.0003F; };
    const auto scalar = [&](const auto& a,const auto& b) {
        const auto actual=sample(a,b,0.5F);
        for (size_t r=0;r<96;++r) for(size_t c=0;c<4;++c) {
            const float x=a.VertexShader.Uniforms.Floats[r][c], y=b.VertexShader.Uniforms.Floats[r][c];
            const float expected=(r<89 || r==90 || r==91) ? x+(y-x)*0.5F : y;
            Require(near(actual[r][c],expected),"whole-draw scalar fallback changed");
        }
    };
    auto before=make(), after=before;
    for (size_t i=0;i<10;++i) put(after,20+3*i,turn);
    // Orthogonal-looking non-matrices and boundary sentinels must remain scalar.
    for (size_t r : {0U,7U,10U,17U,19U,50U,76U,80U,81U,82U,88U,90U,91U}) {
        before.VertexShader.Uniforms.Floats[r]={1,2,3,4};
        after.VertexShader.Uniforms.Floats[r]={-1,6,-3,8};
    }
    Sm3dlPicaVisualFrame aFrame,bFrame;
    aFrame.Sequence=1; bFrame.Sequence=2;
    aFrame.Draws.push_back(before); bFrame.Draws.push_back(after);
    Sm3dlPicaPreparedVisualTransition prepared;
    Require(prepared.Prepare(aFrame,bFrame),"factored transition prepare failed");
    for(float alpha : {0.0F,1.0F/3,0.5F,2.0F/3,1.0F}) {
        const auto values=sample(before,after,alpha);
        Sm3dlPicaVisualFrameViewSample view;
        Sm3dlPicaVisualFrameSample frame;
        Require(prepared.Sample(aFrame,bFrame,alpha,view) && view.Draws.size()==1,
                "factored prepared sample failed");
        Require(SampleSm3dlPicaVisualFrame(aFrame,bFrame,alpha,frame) && frame.Draws.size()==1,
                "factored full-frame sample failed");
        const auto& vu=view.Draws[0].VertexUniforms ? *view.Draws[0].VertexUniforms
            : view.Draws[0].BasePlan->VertexShader.Uniforms;
        Require(vu.Floats==values && frame.Draws[0].VertexShader.Uniforms.Floats==values,
                "draw/full-frame/prepared-view factored output differs");
        if(alpha==0 || alpha==1) {
            const auto& endpoint=alpha==0 ? before : after;
            Require(std::memcmp(values.data(),endpoint.VertexShader.Uniforms.Floats.data(),sizeof(values))==0,
                    "factored endpoint is not bit-exact");
        }
        for(size_t slot=0;slot<10;++slot) {
            const size_t first=20+3*slot;
            for(size_t i=0;i<3;++i) for(size_t j=0;j<3;++j) {
                float dot=0;for(size_t k=0;k<3;++k)dot+=values[first+i][k]*values[first+j][k];
                Require(near(dot,i==j?1.0F:0.0F),"whole-body half turn lost rigidity");
            }
            // The screw goes around (100,20,0), advancing 12 along Z.
            for(size_t i=0;i<3;++i) {
                const float pivot=100*values[first+i][0]+20*values[first+i][1]+values[first+i][3];
                Require(near(pivot,i==0?100.0F:i==1?20.0F:12*alpha),"screw pivot/axial translation wrong");
            }
        }
        for(size_t row=0;row<96;++row) if(!(row>=4&&row<7)&&!(row>=20&&row<50))
            for(size_t c=0;c<4;++c) {
                const float x=before.VertexShader.Uniforms.Floats[row][c],y=after.VertexShader.Uniforms.Floats[row][c];
                const float expected=(row<89||row==90||row==91)?x+(y-x)*alpha:y;
                Require(near(values[row][c],expected),"factoring crossed a proven matrix boundary");
            }
    }
    // Local motion about the shared bind-space joint, followed by a global
    // half turn plus translation. One selected matrix is deliberately sheared.
    before=make(); after=before;
    const Rows local{{{1,0.25F,0,0},{0,0,-1,0},{0,1,0,0}}};
    put(after,20,turn);
    Rows composed{};
    for(size_t i=0;i<3;++i)for(size_t j=0;j<4;++j) {
        composed[i][j]=j==3?turn[i][3]:0;
        for(size_t k=0;k<3;++k)composed[i][j]+=turn[i][k]*local[k][j];
    }
    put(after,23,composed);
    for(float alpha : {1.0F/3,0.5F,2.0F/3}) {
        auto values=sample(before,after,alpha);
        for(size_t r=0;r<3;++r)
            Require(near(100*values[20+r][0]+values[20+r][3],100*values[23+r][0]+values[23+r][3]),
                    "shared joint separated during factored local animation");
    }
    // Original aligned fixed-pivot counterexample, including the static bone.
    before=make();after=before;
    put(after,20,Rows{{{-1,0,0,200},{0,-1,0,0},{0,0,1,0}}});
    for(float alpha : {1.0F/3,0.5F,2.0F/3}) {
        auto values=sample(before,after,alpha);
        for(size_t base : {20U,23U})for(size_t r=0;r<3;++r)
            Require(near(100*values[base+r][0]+values[base+r][3],r==0?100.0F:0.0F),
                    "fixed skeletal pivot moved");
    }
    // Unchanged first bone reserves its rows. B's translation must never
    // make [A.row1,A.row2,B.row0] become a reference matrix.
    before=make();after=before;
    put(after,23,Rows{{{1,0,0,1},{0,-1,0,0},{0,0,-1,0}}});
    auto values=sample(before,after,0.5F);
    for(size_t r=0;r<3;++r) Require(values[20+r]==identity[r],"unchanged palette slot was split");
    Require(near(values[23][3],0.5F)&&near(values[24][1],0)&&near(values[25][2],0),
            "local residual unexpectedly used a second per-bone motion");
    // Ref must be selected, not a stale lower-numbered slot; only slot 9 used.
    before=make(); before.VertexBindings[0].Bytes.assign(10,9); after=before;
    put(after,47,turn);
    values=sample(before,after,0.5F);
    Require(near(std::abs(values[47][1]),1),"last active palette slot was not factored");
    for(size_t r=20;r<47;++r) Require(values[r]==before.VertexShader.Uniforms.Floats[r],"unused slot changed");
    // Model-view has its own output space and rigid motion.
    before=make();after=before;put(after,4,turn);
    values=sample(before,after,0.5F);
    Require(near(std::abs(values[4][1]),1),"model-view turn flattened");
    for(size_t r=20;r<50;++r)Require(values[r]==before.VertexShader.Uniforms.Floats[r],"model-view motion leaked into palette");
    // Nonuniform column scale stays in the residual; tiny and pure rotations
    // do not suffer screw-axis cancellation. Reflections fall back as a group.
    before=make();after=before;
    for(size_t slot=0;slot<10;++slot)for(size_t r=0;r<3;++r) {
        before.VertexShader.Uniforms.Floats[20+3*slot+r][r]=float(r+1);
        Rows scaled=turn;
        for(size_t i=0;i<3;++i)for(size_t j=0;j<3;++j)scaled[i][j]*=float(j+1);
        put(after,20+3*slot,scaled);
    }
    values=sample(before,after,0.5F);
    Require(near(std::abs(values[20][1]),2)&&near(std::abs(values[21][0]),1)&&near(values[22][2],3),
            "column scale convention lost");
    for(float angle : {0.0F,1e-7F,1e-4F,3.1415925F}) {
        before=make();after=before;
        Rows motion{{{std::cos(angle),-std::sin(angle),0,10},{std::sin(angle),std::cos(angle),0,2},{0,0,1,3}}};
        for(size_t i=0;i<10;++i)put(after,20+3*i,motion);
        values=sample(before,after,0.5F);
        Require(near(values[20][0],std::cos(angle/2))&&near(values[21][0],std::sin(angle/2)),"near-zero/pi screw rotation unstable");
        Require(near(values[22][3],1.5F),"screw translation lost");
    }
    before=make();after=before;
    for(size_t i=0;i<10;++i)put(after,20+3*i,turn);
    auto unknownBefore=before,unknownAfter=after;
    unknownBefore.VertexShader.TemporalProgram.reset();unknownAfter.VertexShader.TemporalProgram.reset();
    scalar(unknownBefore,unknownAfter);
    auto changed=after;changed.VertexShader.Uniforms.BooleanMask^=8;scalar(before,changed);
    changed=after;changed.VertexShader.Uniforms.Integers[0][0]=1;scalar(before,changed);
    changed=after;changed.VertexShader.Uniforms.Floats[92][3]=3;scalar(before,changed);
    changed=after;changed.VertexShader.Uniforms.Floats[93][3]=4;scalar(before,changed);
    changed=after;changed.VertexBindings[0].Bytes[0]=1;scalar(before,changed);
    changed=after;changed.VertexBindings[0].Bytes.clear();scalar(before,changed);
    // Singular ModelView (c4..c6) fails factored CMB motion, so c4..c6 keeps
    // its scalar fallback while valid active palette slots fall back to
    // per-bone rigid SLERP (avoiding chord-shrinking linear floats).
    changed=after;changed.VertexShader.Uniforms.Floats[4][0]=0;
    {
        const auto actual=sample(before,changed,0.5F);
        for (size_t r=0;r<96;++r) {
            if (r>=20 && r<50) continue;
            for (size_t c=0;c<4;++c) {
                const float x=before.VertexShader.Uniforms.Floats[r][c];
                const float y=changed.VertexShader.Uniforms.Floats[r][c];
                const float expected=(r<89 || r==90 || r==91) ? x+(y-x)*0.5F : y;
                Require(near(actual[r][c],expected),
                        "singular ModelView fallback altered ModelView or non-palette rows");
            }
        }
        for (size_t slot=0;slot<10;++slot) {
            const size_t first=20+3*slot;
            Require(near(actual[first][0],0.0F) && near(std::abs(actual[first][1]),1.0F),
                    "valid palette slot did not fall back to rigid SLERP on singular ModelView");
            for (size_t i=0;i<3;++i) for (size_t j=0;j<3;++j) {
                float dot=0.0F;
                for (size_t k=0;k<3;++k) dot+=actual[first+i][k]*actual[first+j][k];
                Require(near(dot,i==j ? 1.0F : 0.0F),
                        "per-bone SLERP fallback lost orthogonality");
            }
        }
    }
    for(size_t i=0;i<10;++i) before.VertexShader.Uniforms.Floats[20+3*i][0]=-1;
    scalar(before,after); // all reference candidates reflected
    // Indexed 16-bit fetch uses BaseVertex; smooth skinning consumes exactly
    // the enabled components, including slot 9 and ignoring unused garbage.
    before=make(); before.Indexed=true;before.IndicesAre16Bit=true;before.BaseVertex=-5;before.VertexCount=1;
    before.IndexBytes={5,0};before.VertexBindings[0].ByteStride=4;
    before.VertexBindings[0].Bytes={9,0,255,255};before.VertexAttributes[0].ComponentCount=4;
    before.VertexShader.Uniforms.BooleanMask=12;before.VertexShader.Uniforms.Floats[92][3]=2;
    after=before;put(after,20,turn);put(after,47,turn);
    values=sample(before,after,0.5F);
    Require(near(std::abs(values[47][1]),1)&&near(std::abs(values[20][1]),1),"indexed/smooth palette selection failed");
    for(float count : {3.0F,4.0F}) {
        before.VertexShader.Uniforms.Floats[92][3]=count;
        before.VertexBindings[0].Bytes={9,0,1,2};after=before;
        for(size_t slot : {0U,1U,2U,9U})put(after,20+3*slot,turn);
        values=sample(before,after,0.5F);
        Require(near(std::abs(values[23][1]),1),"third influence was omitted");
        Require(near(std::abs(values[26][1]),count==4?1.0F:0.0F),"fourth influence selection wrong");
    }
    // Unskinned draws consume only slot zero even with no bone-index input.
    before=make();before.VertexShader.Uniforms.BooleanMask=0;before.VertexAttributes.clear();before.VertexBindings.clear();
    after=before;put(after,20,turn);values=sample(before,after,0.5F);
    Require(near(std::abs(values[20][1]),1),"unskinned palette transform flattened");
    // A bad address or changed mode must also reject the independent view group.
    before=make();after=before;put(after,4,turn);
    before.VertexBindings[0].Bytes[0]=10;after.VertexBindings[0].Bytes[0]=10;scalar(before,after);
    before=make();after=before;put(after,4,turn);
    before.VertexShader.Uniforms.Floats[89][3]=2;after.VertexShader.Uniforms.Floats[89][3]=2;scalar(before,after);
    // Non-identity reference endpoints catch the multiplication order:
    // D = M1 * inverse(M0), with an X-oriented source and Y screw motion.
    before=make();after=before;
    const Rows sourcePose{{{1,0,0,7},{0,0,-1,-3},{0,1,0,11}}};
    const Rows targetPose{{{-1,0,0,193},{0,0,-1,3},{0,-1,0,-111}}};
    const Rows expectedMid{{{0,1,0,161},{0,0,-1,0},{-1,0,0,43}}};
    for(size_t slot=0;slot<10;++slot){put(before,20+3*slot,sourcePose);put(after,20+3*slot,targetPose);}
    values=sample(before,after,0.5F);
    for(size_t r=0;r<3;++r)for(size_t c=0;c<4;++c)
        Require(near(values[20+r][c],expectedMid[r][c]),"relative screw used the wrong coordinate space/order");
    // Any non-finite used residual rejects BOTH groups without partial writes.
    before=make();after=before;put(after,4,turn);
    after.VertexShader.Uniforms.Floats[49][3]=std::numeric_limits<float>::quiet_NaN();
    values=sample(before,after,0.5F);
    Require(near(values[4][0],0)&&near(values[4][3],100)&&std::isnan(values[49][3]),
            "invalid residual left partially factored output");
    // A limb swinging 40 degrees in slot 0 against a body whose nine other
    // bones only translate: the common motion must be the body's. The limb as
    // reference would carry the body along the limb's arc (the Iron Knuckle
    // in the title demo trembled by up to 17 pixels on synthetic samples).
    before=make();after=before;
    {
        const float c=std::cos(0.698132F), s=std::sin(0.698132F);
        put(after,20,Rows{{{c,-s,0,30},{s,c,0,-12},{0,0,1,5}}});
        for(size_t slot=1;slot<10;++slot) put(after,20+3*slot,Rows{{{1,0,0,4},{0,1,0,10},{0,0,1,-6}}});
        values=sample(before,after,0.5F);
        for(size_t slot=1;slot<10;++slot) {
            const size_t first=20+3*slot;
            Require(near(values[first][3],2)&&near(values[first+1][3],5)&&near(values[first+2][3],-3),
                    "body bones left the straight path: a swinging limb was the reference");
            Require(near(values[first][0],1)&&near(values[first+1][1],1)&&near(values[first][1],0),
                    "body bones rotated with the swinging limb");
        }
    }
    // Signed-zero and cancellation-heavy endpoint copy (not x+(y-x)*1).
    before=make();after=before;
    before.VertexShader.Uniforms.Floats[20][3]=1e20F;after.VertexShader.Uniforms.Floats[20][3]=1;
    before.VertexShader.Uniforms.Floats[21][3]=-0.0F;
    values=sample(before,after,0);
    Require(std::signbit(values[21][3]),"endpoint lost signed zero");
    values=sample(before,after,1);
    Require(values[20][3]==1,"endpoint suffered cancellation");
}

// An actor drawn in pieces: the body draw references a still bone and the
// arm bone, the hand draw only the arm bone (same matrix, same joint). Each
// draw choosing its own reference would move the shared joint along two
// paths on the synthetic frame (0.5,0.5) vs (0.707,0.707): the hand detached.
// Draws of one actor share the body's motion; without actor evidence each
// draw keeps its own.
void TestSharedActorPaletteMotion() {
    using namespace Sm3dlNativeGame;
    using Rows = std::array<std::array<float,4>,3>;
    const Rows identity{{{1,0,0,0},{0,1,0,0},{0,0,1,0}}};
    const Rows quarter{{{0,-1,0,0},{1,0,0,0},{0,0,1,0}}};
    const auto put = [](auto& plan, size_t first, const Rows& rows) {
        for (size_t i=0; i<3; ++i) plan.VertexShader.Uniforms.Floats[first+i]=rows[i];
    };
    const auto make = [&](std::vector<uint8_t> bones, uint64_t owner, uint64_t slot) {
        Sm3dlPicaVulkanDrawPlan plan;
        auto program = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        program->AffineLayout = kSm3dlCmbAffineLayout;
        plan.VertexShader.TemporalProgram = program;
        plan.VertexShader.StateKey = 17;
        plan.VertexShader.Uniforms.BooleanMask = 4;
        plan.VertexShader.Uniforms.Floats[93] = {0,1,2,3};
        plan.VertexShader.Uniforms.Floats[95] = {3,4,5,32};
        plan.VertexCount = static_cast<uint32_t>(bones.size());
        plan.VertexAttributes.push_back({6,0,Sm3dlPicaVertexFormat::UnsignedByte,1,0});
        Sm3dlPicaVulkanVertexBinding binding;
        binding.ByteStride = 1;
        binding.Bytes = bones;
        plan.VertexBindings.push_back(binding);
        put(plan,4,identity);
        for (size_t i=0;i<10;++i) put(plan,20+3*i,identity);
        plan.Composition.TemporalIdentity = {owner, 0x100, 0x200, slot, owner ? 1U : 0U};
        if (!owner) plan.Composition.TemporalIdentity = {};
        return plan;
    };
    for (const uint64_t owner : {uint64_t{0x77}, uint64_t{0}}) {
        auto body = make({0,1}, owner, 1), hand = make({0}, owner, 2);
        auto bodyAfter = body, handAfter = hand;
        put(bodyAfter,23,quarter);   // arm bone: body slot 1
        put(handAfter,20,quarter);   // same bone: hand slot 0
        Sm3dlPicaVisualFrame aFrame,bFrame;
        aFrame.Sequence=1; bFrame.Sequence=2;
        aFrame.Draws={body,hand}; bFrame.Draws={bodyAfter,handAfter};
        Sm3dlPicaPreparedVisualTransition prepared;
        Require(prepared.Prepare(aFrame,bFrame),"actor transition prepare failed");
        for (float alpha : {0.25F,0.5F,0.75F}) {
            Sm3dlPicaVisualFrameSample frame;
            Sm3dlPicaVisualFrameViewSample view;
            Require(SampleSm3dlPicaVisualFrame(aFrame,bFrame,alpha,frame) && frame.Draws.size()==2,
                    "actor full-frame sample failed");
            Require(prepared.Sample(aFrame,bFrame,alpha,view) && view.Draws.size()==2,
                    "actor prepared sample failed");
            const auto viewFloats = [&](size_t i) -> const auto& {
                return view.Draws[i].VertexUniforms ? view.Draws[i].VertexUniforms->Floats
                    : view.Draws[i].BasePlan->VertexShader.Uniforms.Floats;
            };
            const auto& bodyFloats = frame.Draws[0].VertexShader.Uniforms.Floats;
            const auto& handFloats = frame.Draws[1].VertexShader.Uniforms.Floats;
            Require(viewFloats(0)==bodyFloats && viewFloats(1)==handFloats,
                    "actor full-frame and prepared-view outputs differ");
            // Joint (1,0,0) in the arm bone's space.
            float gap = 0;
            for (size_t r=0;r<3;++r)
                gap = std::max(gap, std::abs((bodyFloats[23+r][0]+bodyFloats[23+r][3]) -
                                             (handFloats[20+r][0]+handFloats[20+r][3])));
            if (owner) Require(gap < 1e-5F, "hand separated from the arm across draws of one actor");
            else Require(gap > 0.1F, "draws without actor evidence were grouped");
        }
    }
    // The actor swaps its hand piece between the two frames (open -> closed):
    // the new piece has no previous match. Its bone is the arm bone the body
    // also uses, so it must follow exactly that bone's path instead of being
    // shown at the new pose while the body is still in between.
    // (Without actor evidence the legacy matcher pairs the pieces by order.)
    for (const uint64_t owner : {uint64_t{0x77}}) {
        auto body = make({0,1}, owner, 1);
        auto openHand = make({0}, owner, 2), closedHand = make({0}, owner, 3);
        auto bodyAfter = body;
        put(bodyAfter,23,quarter);
        put(closedHand,20,quarter);
        Sm3dlPicaVisualFrame aFrame,bFrame;
        aFrame.Sequence=1; bFrame.Sequence=2;
        aFrame.Draws={body,openHand}; bFrame.Draws={bodyAfter,closedHand};
        Sm3dlPicaPreparedVisualTransition prepared;
        Require(prepared.Prepare(aFrame,bFrame),"swapped-piece transition prepare failed");
        Sm3dlPicaVisualFrameSample frame;
        Sm3dlPicaVisualFrameViewSample view;
        Require(SampleSm3dlPicaVisualFrame(aFrame,bFrame,0.5F,frame) && frame.Draws.size()==2,
                "swapped-piece full-frame sample failed");
        Require(prepared.Sample(aFrame,bFrame,0.5F,view) && view.Draws.size()==2,
                "swapped-piece prepared sample failed");
        const auto& bodyFloats = frame.Draws[0].VertexShader.Uniforms.Floats;
        const auto& handFloats = frame.Draws[1].VertexShader.Uniforms.Floats;
        const auto& viewHand = view.Draws[1].VertexUniforms ? view.Draws[1].VertexUniforms->Floats
            : view.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
        Require(viewHand==handFloats, "swapped piece differs between full-frame and prepared view");
        for (size_t r=0;r<3;++r) {
            Require(handFloats[20+r]==bodyFloats[23+r], "swapped hand piece left the arm bone's path");
        }
    }
}

void TestPeriodicTextureInterpolationContract() {
    using namespace Fast::Renderer3ds;
    std::array<std::array<float,4>,96> a{},b{},output{};
    a[10][3]=0.875F; b[10][3]=0.125F;
    PicaTextureTranslations before{},after{};
    before[0].UniformRow=after[0].UniformRow=10;
    before[0].CoordinateSet=after[0].CoordinateSet=0;
    before[0].InputRegister=after[0].InputRegister=3;
    before[0].Wrap=after[0].Wrap=PicaTextureWrap::Repeat;
    const auto run = [&](float alpha) {
        output[10][3]=0.5F;
        InterpolatePicaTextureTranslations(a,b,before,after,alpha,output);
        return output[10][3];
    };
    Require(run(0.5F)==1.0F,"shared renderer did not unwrap a proven UV translation");
    for (float alpha : {0.0F,1.0F,-1.0F,2.0F,std::numeric_limits<float>::quiet_NaN()})
        Require(run(alpha)==0.5F,"periodic refinement changed a caller-owned endpoint/invalid sample");
    // Exact half-period tie at CoordinateScale = 2 (uniform period 0.5, delta -0.75 -> -0.25) keeps scalar.
    before[0].CoordinateScale=after[0].CoordinateScale=2.0F;
    Require(run(0.5F)==0.5F,"exact half-period tie at scale 2 changed scalar output");
    // Mismatched or zero/non-finite CoordinateScale must be refused.
    before[0].CoordinateScale=1.0F; after[0].CoordinateScale=2.0F;
    Require(run(0.5F)==0.5F,"mismatched endpoint CoordinateScale was wrapped");
    before[0].CoordinateScale=after[0].CoordinateScale=0.0F;
    Require(run(0.5F)==0.5F,"zero CoordinateScale was wrapped");
    // Proven constant non-unit CoordinateScale unwraps modulo period / |scale|.
    a[10][3]=0.45F; b[10][3]=0.05F;
    before[0].CoordinateScale=after[0].CoordinateScale=2.0F;
    Require(std::abs(run(0.5F)-0.5F)<1e-6F,"scale-2 Repeat wrap did not stay on path");
    a[10][3]=1.95F; b[10][3]=0.05F;
    before[0].CoordinateScale=after[0].CoordinateScale=0.5F;
    Require(std::abs(run(0.5F)-2.0F)<1e-6F,"scale-0.5 Repeat wrap did not stay on path");
    before[0].Wrap=after[0].Wrap=PicaTextureWrap::MirroredRepeat;
    a[10][3]=0.95F; b[10][3]=0.05F;
    before[0].CoordinateScale=after[0].CoordinateScale=-2.0F;
    Require(std::abs(run(0.5F)-1.0F)<1e-6F,"scale--2 MirroredRepeat wrap did not stay on path");
    before[0].Wrap=after[0].Wrap=PicaTextureWrap::Repeat;
    a[10][3]=0.875F; b[10][3]=0.125F;
    before[0].CoordinateScale=after[0].CoordinateScale=1.0F;
    after[0].InputRegister=0;
    Require(run(0.5F)==0.5F,"changed source route was blended periodically");
    after[0].InputRegister=before[0].InputRegister;
    a[10][3]=std::numeric_limits<float>::infinity();
    Require(run(0.5F)==0.5F,"non-finite endpoint was wrapped");
    a[10][3]=0.75F; b[10][3]=0.25F;
    Require(run(0.5F)==0.5F,"exact half-period tie changed scalar output");
}

// A captured CMB board draw: clouds use c10.w as a post-matrix UV
// translation. 0.99888891 -> 0 is a repeat seam, not a half-texture pan.
void TestPeriodicTextureTranslationSampling() {
    using namespace Sm3dlNativeGame;
    const auto make = [] {
        Sm3dlPicaVulkanDrawPlan plan;
        auto program = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        program->AffineLayout = kSm3dlCmbAffineLayout;
        program->CmbTextureCoordinates = {true, true, true};
        plan.VertexShader.TemporalProgram = program;
        plan.VertexShader.StateKey = 0x0F8A8E0C7D2C1963ULL;
        plan.Composition.TemporalIdentity = {0, 0x100, 0x200, 1, 1};
        auto& u = plan.VertexShader.Uniforms;
        u.BooleanMask = 98;
        u.Floats[4] = {1,0,0,0}; u.Floats[5] = {0,1,0,0}; u.Floats[6] = {0,0,1,0};
        for (size_t row : {10U,14U,17U}) {
            u.Floats[row] = {1,-0.0F,0,0};
            u.Floats[row+1] = {0,1,0,0};
        }
        u.Floats[89] = {0,0,0,2}; // board, NOT a factored model palette
        u.Floats[91] = {0.000122073994F,1,1,0};
        u.Floats[92] = {1,0,0,1};
        u.Floats[93] = {0,1,2,3};
        u.Floats[95] = {3,4,5,32};
        plan.State.Textures[0].Enabled = true;
        plan.State.Textures[0].WrapS = plan.State.Textures[0].WrapT = 2;
        plan.Textures.push_back({.Slot=0, .State=plan.State.Textures[0]});
        plan.VertexAttributes.push_back({2,2,Sm3dlPicaVertexFormat::UnsignedByte,4,0});
        Sm3dlPicaVulkanVertexBinding colors;
        colors.Binding = 2; colors.ByteStride = 4; colors.Bytes = {100,110,120,255};
        plan.VertexBindings.push_back(colors);
        plan.VertexCount = 1;
        return plan;
    };
    // liftedEnd is a known equivalent endpoint, not an implementation of the
    // wrap algorithm. For a seam 0.9989 -> 0 the visible path ends at 1.
    const auto check = [&](Sm3dlPicaVulkanDrawPlan a, Sm3dlPicaVulkanDrawPlan b,
                           size_t row, float liftedEnd, const char* message) {
        // The bridge consumes these copies of the decoded sampler state.
        for (auto* plan : {&a,&b}) {
            plan->Textures.clear();
            for (uint8_t unit=0; unit<3; ++unit)
                if (a.State.Textures[unit].Enabled || b.State.Textures[unit].Enabled)
                    plan->Textures.push_back({.Slot=unit, .State=plan->State.Textures[unit]});
        }
        const auto aFloats = a.VertexShader.Uniforms.Floats, bFloats = b.VertexShader.Uniforms.Floats;
        Sm3dlPicaVisualFrame before, after;
        before.Sequence = 915; after.Sequence = 916;
        before.Draws = {a}; after.Draws = {b};
        Sm3dlPicaPreparedVisualTransition prepared;
        Require(prepared.Prepare(before,after), "texture transition prepare failed");
        Sm3dlPicaVisualFrameViewSample view; // deliberately reused after alpha 0
        for (float alpha : {0.0F,0.5F,1.0F/3.0F,2.0F/3.0F,1.0F,0.5F,0.0F}) {
            Sm3dlPicaVulkanDrawPlan draw;
            Sm3dlPicaVisualFrameSample frame;
            Require(InterpolateSm3dlPicaVisualDraw(a,b,alpha,draw) &&
                    SampleSm3dlPicaVisualFrame(before,after,alpha,frame) &&
                    prepared.Sample(before,after,alpha,view), "texture sample failed");
            Require(frame.MatchedDraws == 1 && view.MatchedDraws == 1 && view.Draws.size() == 1,
                    "texture test lost native matching");
            const auto& values = draw.VertexShader.Uniforms.Floats;
            const auto& viewed = view.Draws[0].VertexUniforms ? view.Draws[0].VertexUniforms->Floats
                : view.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
            Require(values == viewed && values == frame.Draws[0].VertexShader.Uniforms.Floats,
                    "draw/full-frame/prepared texture interpolation differs");
            if (alpha == 0 || alpha == 1) {
                const auto& expected = alpha == 0 ? aFloats : bFloats;
                Require(std::memcmp(values.data(),expected.data(),sizeof(values)) == 0,
                        "texture interpolation changed an endpoint (including signed zero)");
            } else {
                const float expected = aFloats[row][3] + (liftedEnd-aFloats[row][3])*alpha;
                // Compare final S/T at a vertex, including input quantization
                // and a non-unit linear part, rather than a uniform-array hash.
                const auto uv = [&](float translation) {
                    return double(values[row][0])*1024.0*aFloats[91][0] +
                           double(values[row][1])*2048.0*aFloats[91][0] + values[row][2] + translation;
                };
                Require(std::abs(uv(values[row][3])-uv(expected)) < 1e-6, message);
                if (liftedEnd == bFloats[row][3])
                    Require(values[row][3] == expected, "ordinary scalar rounding changed");
                for (size_t r=0; r<96; ++r) for (size_t c=0; c<4; ++c) {
                    if (r == row && c == 3) continue;
                    const float scalar = r < 89 || r == 90 || r == 91
                        ? aFloats[r][c]+(bFloats[r][c]-aFloats[r][c])*alpha : bFloats[r][c];
                    Require(values[r][c] == scalar, "periodic policy touched an unrelated component");
                }
            }
            Require(draw.VertexBindings[0].ResolvedBytes()[0] == b.VertexBindings[0].ResolvedBytes()[0],
                    "texture policy changed discrete vertex colors");
        }
        Require(before.Draws[0].VertexShader.Uniforms.Floats == aFloats &&
                after.Draws[0].VertexShader.Uniforms.Floats == bFloats, "texture endpoints were mutated");
    };
    auto a=make(), b=a;
    a.VertexShader.Uniforms.Floats[10][3] = 0.99888891F;
    b.VertexBindings[0].Bytes[0] = 101;
    a.VertexShader.Uniforms.Floats[20] = {228.074738F,-0.00248193741F,-224.459167F,-0.000244140625F};
    b.VertexShader.Uniforms.Floats[20] = {228.833298F,0.0100636492F,-223.685776F,0.000244140625F};
    a.VertexShader.Uniforms.Floats[76] = {0.712733507F,0.164386511F,0.681900203F,2412.73706F};
    b.VertexShader.Uniforms.Floats[76] = {0.715104043F,0.164238676F,0.679449737F,2412.55225F};
    check(a,b,10,1.0F,"captured cloud scroll crossed half the texture");
    check(b,a,10,-0.00111109F,"reverse repeat seam took the long path");
    auto from=a, to=b;
    from.VertexShader.Uniforms.Floats[10][0]=2; to.VertexShader.Uniforms.Floats[10][0]=4;
    from.VertexShader.Uniforms.Floats[10][1]=to.VertexShader.Uniforms.Floats[10][1]=-3;
    check(from,to,10,1,"post-linear UV period was incorrectly divided by matrix/input scale");
    from=a; to=b;
    from.VertexShader.Uniforms.Floats[10][3]=0.125F; to.VertexShader.Uniforms.Floats[10][3]=0.375F;
    check(from,to,10,0.375F,"non-wrapping scroll changed");
    for (uint8_t mode : {0U,1U,4U,5U,6U,7U}) {
        from=a; to=b; from.State.Textures[0].WrapS=to.State.Textures[0].WrapS=mode;
        check(from,to,10,0,"clamp/border/unproven wrap mode was treated as periodic");
    }
    from=a; to=b; from.State.Textures[0].WrapS=to.State.Textures[0].WrapS=3;
    from.VertexShader.Uniforms.Floats[10][3]=1.875F; to.VertexShader.Uniforms.Floats[10][3]=0.125F;
    check(from,to,10,2.125F,"mirrored repeat did not use period two");
    from.VertexShader.Uniforms.Floats[10][3]=0.875F;
    check(from,to,10,0.125F,"mirrored repeat was incorrectly reduced modulo one");
    from=a; to=b; to.State.Textures[0].WrapS=3;
    check(from,to,10,0,"changed endpoint wrap modes acquired a periodic path");
    from=a; to=b; from.VertexShader.TemporalProgram.reset(); to.VertexShader.TemporalProgram.reset();
    check(from,to,10,0,"unknown shader acquired CMB translation semantics");
    from=a; to=b;
    auto unproven=std::make_shared<Sm3dlPicaTemporalVertexProgram>(*a.VertexShader.TemporalProgram);
    unproven->CmbTextureCoordinates={};
    from.VertexShader.TemporalProgram=to.VertexShader.TemporalProgram=unproven;
    check(from,to,10,0,"unproven output mapping acquired translation semantics");
    for (unsigned gate=0; gate<6; ++gate) {
        from=a; to=b;
        for (auto* plan : {&from,&to}) {
            auto& u=plan->VertexShader.Uniforms;
            if (gate==0) u.BooleanMask &= ~2U;
            if (gate==1) u.BooleanMask &= ~64U;
            if (gate==2) u.Floats[89][3]=3;
            if (gate==3) { u.Floats[89][3]=0; u.Floats[92][0]=4; }
            if (gate==4) plan->State.Textures[0].Type=3;
            if (gate==5) plan->FragmentShader.Uniforms.FragmentControl[2] |= 1U << 10U;
        }
        check(from,to,10,0,"unproven/disabled/procedural/projective route was wrapped");
    }
    // Board ignores c92; the model's ordinary UV branch is also proven.
    for (float mode : {0.0F,1.0F,2.0F}) {
        from=make(); to=from;
        from.VertexShader.Uniforms.Floats[10][3]=0.99888891F;
        from.VertexShader.Uniforms.Floats[89][3]=to.VertexShader.Uniforms.Floats[89][3]=mode;
        if (mode==2) from.VertexShader.Uniforms.Floats[92][0]=to.VertexShader.Uniforms.Floats[92][0]=4;
        check(from,to,10,1,"active CMB UV branch was not wrapped");
    }
    // Each unit and S/T axis: rows 12/13/16/19 are never guessed translations.
    for (uint8_t unit=0; unit<3; ++unit) for (uint8_t axis=0; axis<2; ++axis) {
        from=make(); to=from;
        const size_t row=std::array<size_t,3>{10,14,17}[unit]+axis;
        for (auto* plan : {&from,&to}) {
            plan->State.Textures[0].Enabled=false;
            auto& texture=plan->State.Textures[unit];
            texture.Enabled=true; texture.WrapS=texture.WrapT=2;
        }
        from.VertexShader.Uniforms.Floats[row][3]=0.875F; to.VertexShader.Uniforms.Floats[row][3]=0.125F;
        check(from,to,row,1.125F,"texture unit/axis mapping was lost");
    }
    for (size_t row : {12U,13U,16U,19U,8U,76U}) {
        from=make(); to=from;
        from.VertexShader.Uniforms.Floats[row][3]=0.875F; to.VertexShader.Uniforms.Floats[row][3]=0.125F;
        check(from,to,row,0.125F,"an unproven uniform row was wrapped");
    }
    // row.z and row.w both multiply homogeneous 1 in the proven branch.
    from=make(); to=from;
    from.VertexShader.Uniforms.Floats[10][2]=0.125F; from.VertexShader.Uniforms.Floats[10][3]=0.875F;
    to.VertexShader.Uniforms.Floats[10][2]=0.25F; to.VertexShader.Uniforms.Floats[10][3]=-0.25F;
    check(from,to,10,0.75F,"combined additive translation lost its period");
    // Unit 2 can share coordinate 1: all consumers must agree on periodicity.
    for (uint8_t secondWrap : {0U,2U,3U}) {
        from=make(); to=from;
        for (auto* plan : {&from,&to}) {
            plan->State.Textures[0].Enabled=false;
            plan->State.Texture2UsesCoordinate1=true;
            for (uint8_t unit : {1U,2U}) {
                plan->State.Textures[unit].Enabled=true;
                plan->State.Textures[unit].WrapS=unit==1 ? 2U : secondWrap;
                plan->State.Textures[unit].WrapT=2;
            }
        }
        from.VertexShader.Uniforms.Floats[14][3]=1.875F; to.VertexShader.Uniforms.Floats[14][3]=0.125F;
        check(from,to,14,secondWrap==0 ? 0.125F : 2.125F,"aliased coordinate ignored a sampler consumer");
    }
}

// B42: Non-CMB (NW4C / SM3DL) periodic texture scroll wrap (e.g. World 6-1 waterfall).
void TestGenericNw4cPeriodicTextureScroll() {
    using namespace Sm3dlNativeGame;
    const auto f1 = [](uint32_t op, uint32_t dst, uint32_t src1, uint32_t src2, uint32_t swiz) -> uint32_t {
        return (op << 26U) | (dst << 21U) | (src1 << 12U) | (src2 << 7U) | swiz;
    };
    const auto swizDesc = [](uint32_t mask) -> uint32_t {
        // xyzw swizzle = (0<<6)|(1<<4)|(2<<2)|3 = 0x1B for src1, src2, src3.
        return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    constexpr uint32_t kOpAdd = 0x00U;
    constexpr uint32_t kOpDp4 = 0x02U;
    constexpr uint32_t kOpMul = 0x08U;
    constexpr uint32_t kOpEnd = 0x22U;

    const auto makeOutputSemantics = [] {
        std::array<std::array<uint8_t, 2>, 24> sem;
        for (auto& s : sem) s = {0xffU, 0xffU};
        // o0.xyzw = Position (semantics 0..3), o2.xy = TexCoord0 (12, 13).
        sem[0] = {0U, 0U}; sem[1] = {0U, 1U}; sem[2] = {0U, 2U}; sem[3] = {0U, 3U};
        sem[12] = {2U, 0U}; sem[13] = {2U, 1U};
        return sem;
    };

    // Case A: NW4C 2x4 DP4 waterfall shader (c10/c11 -> o2.xy, c86..c89 -> o0.xyzw),
    // with 2-component UV attribute v2 = (u, v, 0, 1).
    {
        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        prog->UsesWorldProjectionRows = true;
        prog->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
            f1(kOpDp4, 0U, 32U + 86U, 0U, 1U), // o0.x = dot(c86, v0)
            f1(kOpDp4, 0U, 32U + 87U, 0U, 2U), // o0.y = dot(c87, v0)
            f1(kOpDp4, 0U, 32U + 88U, 0U, 3U), // o0.z = dot(c88, v0)
            f1(kOpDp4, 0U, 32U + 89U, 0U, 4U), // o0.w = dot(c89, v0)
            f1(kOpDp4, 2U, 32U + 10U, 2U, 1U), // o2.x = dot(c10, v2)
            f1(kOpDp4, 2U, 32U + 11U, 2U, 2U), // o2.y = dot(c11, v2)
            kOpEnd << 26U,
        });
        prog->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        });
        prog->OutputSemantics = makeOutputSemantics();

        const auto makePlan = [&] {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.VertexShader.TemporalProgram = prog;
            plan.VertexShader.StateKey = 0xB4200001ULL;
            plan.Composition.TemporalIdentity = {1, 2, 3, 4, 5};
            auto& f = plan.VertexShader.Uniforms.Floats;
            f[86] = {1, 0, 0, 0}; f[87] = {0, 1, 0, 0};
            f[88] = {0, 0, 1, 0}; f[89] = {0, 0, 0, 1};
            f[10] = {1, 0, 0, 0};
            f[11] = {0, 1, 0, 0};
            plan.State.Textures[0].Enabled = true;
            plan.State.Textures[0].Type = 0U;
            plan.State.Textures[0].WrapS = 2U; // Repeat
            plan.State.Textures[0].WrapT = 2U; // Repeat
            plan.Textures.push_back({.Slot = 0, .State = plan.State.Textures[0]});
            plan.VertexAttributes.push_back({0, 0, Sm3dlPicaVertexFormat::Float, 3, 0});
            plan.VertexAttributes.push_back({2, 1, Sm3dlPicaVertexFormat::Float, 2, 0});
            plan.VertexCount = 6U;
            return plan;
        };

        // Waterfall T-scroll wraps 0.983 -> 0.000 (Repeat): midpoint must be ~0.9915 (NOT 0.4915!).
        auto a = makePlan(), b = makePlan();
        a.VertexShader.Uniforms.Floats[11][3] = 0.983F;
        b.VertexShader.Uniforms.Floats[11][3] = 0.000F;
        // Also vary texture scale c11.y (1.0 -> 2.0) and position c86.w (0.95 -> 0.05): neither may wrap!
        a.VertexShader.Uniforms.Floats[11][1] = 1.0F;
        b.VertexShader.Uniforms.Floats[11][1] = 2.0F;
        a.VertexShader.Uniforms.Floats[86][3] = 0.95F;
        b.VertexShader.Uniforms.Floats[86][3] = 0.05F;
        Sm3dlPicaVulkanDrawPlan mid;
        Require(InterpolateSm3dlPicaVisualDraw(a, b, 0.5F, mid), "B42 DP4 draw interpolation failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][3] - 0.9915F) < 1e-4F,
                "B42 DP4 waterfall Repeat wrap blended across half the texture");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][1] - 1.5F) < 1e-6F,
                "B42 DP4 vertex-dependent scale entry was falsely unwrapped");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[86][3] - 0.5F) < 1e-6F,
                "B42 DP4 position uniform was falsely unwrapped");

        // ClampToEdge must NOT unwrap.
        auto clampA = a, clampB = b;
        clampA.State.Textures[0].WrapT = clampB.State.Textures[0].WrapT = 0U;
        Require(InterpolateSm3dlPicaVisualDraw(clampA, clampB, 0.5F, mid), "B42 ClampToEdge failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][3] - 0.4915F) < 1e-5F,
                "B42 ClampToEdge texture was falsely unwrapped");

        // MirroredRepeat uses period 2 (1.983 -> 0.000 wraps to 1.9915; 0.983 -> 0.000 stays 0.4915).
        auto mirA = makePlan(), mirB = makePlan();
        mirA.State.Textures[0].WrapT = mirB.State.Textures[0].WrapT = 3U;
        mirA.VertexShader.Uniforms.Floats[11][3] = 1.983F;
        mirB.VertexShader.Uniforms.Floats[11][3] = 0.000F;
        Require(InterpolateSm3dlPicaVisualDraw(mirA, mirB, 0.5F, mid), "B42 MirroredRepeat p2 failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][3] - 1.9915F) < 1e-4F,
                "B42 MirroredRepeat did not unwrap across period 2");
        mirA.VertexShader.Uniforms.Floats[11][3] = 0.983F;
        Require(InterpolateSm3dlPicaVisualDraw(mirA, mirB, 0.5F, mid), "B42 MirroredRepeat p1 failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][3] - 0.4915F) < 1e-5F,
                "B42 MirroredRepeat wrongly reduced modulo 1");

        // ProcTex enabled must NOT unwrap.
        auto ptA = a, ptB = b;
        ptA.FragmentShader.Uniforms.FragmentControl[2] |= (1U << 10U);
        ptB.FragmentShader.Uniforms.FragmentControl[2] |= (1U << 10U);
        Require(InterpolateSm3dlPicaVisualDraw(ptA, ptB, 0.5F, mid), "B42 ProcTex gate failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[11][3] - 0.4915F) < 1e-5F,
                "B42 ProcTex draw was falsely unwrapped");
    }

    // Case B: Pre-scaled NW4C waterfall shader (r0 = v2 + c12; o2 = r0 * c13),
    // with non-unit scales c13.x = 2.0 (period 0.5) and c13.y = 0.5 (period 2.0).
    {
        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        prog->UsesWorldProjectionRows = true;
        prog->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
            f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
            f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
            f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
            f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
            f1(kOpAdd, 16U, 32U + 12U, 2U, 0U), // r0 = c12 + v2
            f1(kOpMul, 2U, 32U + 13U, 16U, 0U), // o2 = c13 * r0
            kOpEnd << 26U,
        });
        prog->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        });
        prog->OutputSemantics = makeOutputSemantics();

        auto a = Sm3dlPicaVulkanDrawPlan{};
        a.VertexShader.TemporalProgram = prog;
        a.VertexShader.StateKey = 0xB4200002ULL;
        a.Composition.TemporalIdentity = {2, 3, 4, 5, 6};
        a.VertexShader.Uniforms.Floats[86] = {1, 0, 0, 0};
        a.VertexShader.Uniforms.Floats[87] = {0, 1, 0, 0};
        a.VertexShader.Uniforms.Floats[88] = {0, 0, 1, 0};
        a.VertexShader.Uniforms.Floats[89] = {0, 0, 0, 1};
        a.VertexShader.Uniforms.Floats[13] = {2.0F, 0.5F, 1.0F, 1.0F};
        a.State.Textures[0].Enabled = true;
        a.State.Textures[0].Type = 0U;
        a.State.Textures[0].WrapS = 2U;
        a.State.Textures[0].WrapT = 2U;
        a.Textures.push_back({.Slot = 0, .State = a.State.Textures[0]});
        a.VertexAttributes.push_back({0, 0, Sm3dlPicaVertexFormat::Float, 3, 0});
        a.VertexAttributes.push_back({2, 1, Sm3dlPicaVertexFormat::Float, 2, 0});
        a.VertexCount = 6U;
        auto b = a;
        // Scale 2.0 (period 0.5): 0.483 -> 0.000 wraps to 0.4915 (UV 0.983), not 0.2415 (UV 0.483).
        a.VertexShader.Uniforms.Floats[12][0] = 0.483F;
        b.VertexShader.Uniforms.Floats[12][0] = 0.000F;
        // Scale 0.5 (period 2.0): 1.983 -> 0.000 wraps to 1.9915 (UV 0.99575), not 0.9915.
        a.VertexShader.Uniforms.Floats[12][1] = 1.983F;
        b.VertexShader.Uniforms.Floats[12][1] = 0.000F;

        Sm3dlPicaVulkanDrawPlan mid;
        Require(InterpolateSm3dlPicaVisualDraw(a, b, 0.5F, mid), "B42 pre-scaled draw failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[12][0] - 0.4915F) < 1e-4F,
                "B42 pre-scaled scale-2 wrap did not follow shortest path");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[12][1] - 1.9915F) < 1e-4F,
                "B42 pre-scaled scale-0.5 wrap did not follow shortest path");

        // If scale c13.x changes between endpoints (2.0 -> 3.0), c12.x must NOT unwrap.
        auto varB = b;
        varB.VertexShader.Uniforms.Floats[13][0] = 3.0F;
        Require(InterpolateSm3dlPicaVisualDraw(a, varB, 0.5F, mid), "B42 variable-scale failed");
        Require(std::abs(mid.VertexShader.Uniforms.Floats[12][0] - 0.2415F) < 1e-5F,
                "B42 variable-scale pre-linear translation was falsely unwrapped");
    }

    // Case C: End-to-end through GenerateSm3dlPicaVertexShader -> SwizzleWords + OutputSemantics.
    {
        Sm3dlPicaDrawPacket packet;
        packet.VertexShader.Program[0] = f1(kOpDp4, 0U, 32U + 86U, 0U, 1U);
        packet.VertexShader.Program[1] = f1(kOpDp4, 0U, 32U + 87U, 0U, 2U);
        packet.VertexShader.Program[2] = f1(kOpDp4, 0U, 32U + 88U, 0U, 3U);
        packet.VertexShader.Program[3] = f1(kOpDp4, 0U, 32U + 89U, 0U, 4U);
        packet.VertexShader.Program[4] = f1(kOpAdd, 16U, 32U + 12U, 2U, 0U);
        packet.VertexShader.Program[5] = f1(kOpMul, 2U, 32U + 13U, 16U, 0U);
        packet.VertexShader.Program[6] = kOpEnd << 26U;
        packet.VertexShader.ProgramWordCount = 7U;
        packet.VertexShader.Swizzles[0] = swizDesc(0xFU);
        packet.VertexShader.Swizzles[1] = swizDesc(0x8U);
        packet.VertexShader.Swizzles[2] = swizDesc(0x4U);
        packet.VertexShader.Swizzles[3] = swizDesc(0x2U);
        packet.VertexShader.Swizzles[4] = swizDesc(0x1U);
        packet.VertexShader.SwizzleWordCount = 5U;
        packet.Registers[0x2BD] = 0x5U;       // OutputMask: o0 and o2 active
        packet.Registers[0x050] = 0x03020100U; // o0.xyzw = Position (0..3)
        packet.Registers[0x051] = 0x1F1F0D0CU; // o2.xy = TexCoord0 (12, 13)

        Sm3dlPicaDecodedDrawState state;
        Require(DecodeSm3dlPicaDrawState(packet, state), "B42 end-to-end packet decode failed");
        Sm3dlPicaGeneratedVertexShader generated;
        std::string err;
        Require(GenerateSm3dlPicaVertexShader(packet, state, generated, &err),
                "B42 end-to-end GenerateSm3dlPicaVertexShader failed: " + err);
        Require(generated.TemporalProgram != nullptr &&
                    generated.TemporalProgram->SwizzleWords != nullptr &&
                    generated.TemporalProgram->SwizzleWords->size() == 5U &&
                    generated.TemporalProgram->OutputSemantics[12] == std::array<uint8_t, 2>{2U, 0U} &&
                    generated.TemporalProgram->OutputSemantics[13] == std::array<uint8_t, 2>{2U, 1U},
                "B42 GenerateSm3dlPicaVertexShader did not populate SwizzleWords/OutputSemantics");
    }
}

void TestGeometryShaderLowering() {
    // Generic PICA200 geometry shader CPU lowering tests covering Point mode
    // (1-vertex -> 2-triangle quad expansion with winding flip), FixedPrimitive,
    // VariablePrimitive, zero-emission degenerate fallback, and passthrough VS caching.
    constexpr uint32_t kOpAdd = 0x00U;
    constexpr uint32_t kOpMov = 0x13U;
    constexpr uint32_t kOpEnd = 0x22U;
    constexpr uint32_t kOpEmit = 0x2AU;
    constexpr uint32_t kOpSetEmit = 0x2BU;
    const auto f1 = [](uint32_t op, uint32_t dst, uint32_t src1, uint32_t src2, uint32_t desc) {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((src1 & 0x7FU) << 12U) |
               ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    const auto setEmit = [](uint32_t vtxId, bool primEmit, bool winding) {
        return (kOpSetEmit << 26U) | ((vtxId & 3U) << 24U) | (primEmit ? (1U << 23U) : 0U) |
               (winding ? (1U << 22U) : 0U);
    };
    const auto swizAll = []() {
        return 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    const auto readVec4 = [](std::span<const uint8_t> bytes, size_t byteOffset) {
        std::array<float, 4> v{};
        std::memcpy(v.data(), bytes.data() + byteOffset, sizeof(v));
        return v;
    };
    const auto vecNear = [](const std::array<float, 4>& a, const std::array<float, 4>& b) {
        for (size_t i = 0U; i < 4U; ++i) {
            if (std::abs(a[i] - b[i]) > 1e-5F) return false;
        }
        return true;
    };

    // 1. Point mode: VS copies v0 -> o0, v1 -> o1; GS expands 1 point into 2 triangles
    //    (second triangle has inverted winding: emits v1, v0, v2).
    {
        Sm3dlNativeGame::Sm3dlPicaDrawSubmission sub;
        sub.Id = 700U;
        sub.Packet.Registers[0x04FU] = 2U;          // OutmapTotal = 2
        sub.Packet.Registers[0x050U] = 0x03020100U; // o0 -> Position (0..3)
        sub.Packet.Registers[0x051U] = 0x0B0A0908U; // o1 -> Color (8..11)
        sub.Packet.Registers[0x229U] = 2U;          // UseGeometryShader = true
        sub.Packet.Registers[0x251U] = 1U;          // VsOutputCount = 2
        sub.Packet.Registers[0x252U] = 0U;          // Mode = Point
        sub.Packet.Registers[0x289U] = 1U;          // GsInputAttrCount = 2
        sub.Packet.Registers[0x28AU] = 0U;          // GsMainOffset = 0
        sub.Packet.Registers[0x28BU] = 0x76543210U; // Identity permutation
        sub.Packet.Registers[0x28CU] = 0xFEDCBA98U;
        sub.Packet.Registers[0x28DU] = 0x3U;        // GsOutputMask = o0, o1
        sub.Packet.Registers[0x2BDU] = 0x3U;        // VsOutputMask = o0, o1

        sub.Packet.VertexShader.Swizzles[0] = swizAll();
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        sub.Packet.VertexShader.Program[0] = f1(kOpMov, 0U, 0U, 0U, 0U); // o0 = v0
        sub.Packet.VertexShader.Program[1] = f1(kOpMov, 1U, 1U, 0U, 0U); // o1 = v1
        sub.Packet.VertexShader.Program[2] = kOpEnd << 26U;
        sub.Packet.VertexShader.ProgramWordCount = 3U;

        auto& gs = sub.Packet.MutableGeometryShader();
        gs.Swizzles[0] = swizAll();
        gs.SwizzleWordCount = 1U;
        gs.FloatUniforms[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        gs.FloatUniforms[1] = {1.0F, 0.0F, 0.0F, 0.0F};
        gs.FloatUniforms[2] = {0.0F, 1.0F, 0.0F, 0.0F};
        gs.FloatUniforms[3] = {1.0F, 1.0F, 0.0F, 0.0F};
        // o1 = v1 (color); emit 4 corners using c0..c3 + v0 into slots 0, 1, 2 (tri 0), 0 (tri 1 flipped).
        gs.Program[0] = f1(kOpMov, 1U, 1U, 0U, 0U);
        gs.Program[1] = f1(kOpAdd, 0U, 32U + 0U, 0U, 0U);
        gs.Program[2] = setEmit(0U, false, false);
        gs.Program[3] = kOpEmit << 26U;
        gs.Program[4] = f1(kOpAdd, 0U, 32U + 1U, 0U, 0U);
        gs.Program[5] = setEmit(1U, false, false);
        gs.Program[6] = kOpEmit << 26U;
        gs.Program[7] = f1(kOpAdd, 0U, 32U + 2U, 0U, 0U);
        gs.Program[8] = setEmit(2U, true, false);
        gs.Program[9] = kOpEmit << 26U;
        gs.Program[10] = f1(kOpAdd, 0U, 32U + 3U, 0U, 0U);
        gs.Program[11] = setEmit(0U, true, true);
        gs.Program[12] = kOpEmit << 26U;
        gs.Program[13] = kOpEnd << 26U;
        gs.ProgramWordCount = 14U;

        auto& st = sub.State;
        st.Topology = Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::GeometryShader;
        st.ShaderInterface.GeometryShaderEnabled = true;
        st.ShaderInterface.OutputMask = 0x3U;
        st.ShaderInterface.InputRegisterByAttribute[0] = 0U;
        st.ShaderInterface.InputRegisterByAttribute[1] = 1U;
        st.VertexInput.Indexed = false;
        st.VertexInput.VertexCount = 1U;
        st.VertexInput.AttributeCount = 2U;
        st.VertexInput.Attributes[0] = {Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 4U, false};
        st.VertexInput.Attributes[1] = {Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 4U, false};
        st.VertexInput.Loaders[0].ByteStride = 32U;
        st.VertexInput.Loaders[0].ComponentCount = 2U;
        st.VertexInput.Loaders[0].Components[0] = 0U;
        st.VertexInput.Loaders[0].Components[1] = 1U;

        Sm3dlNativeGame::Sm3dlPicaResourceSnapshot vtx;
        vtx.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::VertexLoader;
        vtx.Slot = 0U;
        vtx.Bytes.resize(32U);
        const std::array<float, 4> basePos{2.0F, 3.0F, 0.5F, 1.0F};
        const std::array<float, 4> color{0.25F, 0.5F, 0.75F, 1.0F};
        std::memcpy(vtx.Bytes.data(), basePos.data(), 16U);
        std::memcpy(vtx.Bytes.data() + 16U, color.data(), 16U);
        sub.Resources.push_back(vtx);

        Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache cache;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan gsPlan;
        std::string err;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(sub, gsPlan, &err, &cache),
                "Point-mode GS draw plan failed: " + err);
        Require(gsPlan.State.Topology == Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::TriangleList &&
                    !gsPlan.State.ShaderInterface.GeometryShaderEnabled && !gsPlan.Indexed &&
                    gsPlan.VertexCount == 6U && !gsPlan.GeometryIdentityAvailable &&
                    gsPlan.VertexBindings.size() == 2U && gsPlan.VertexBindings[0].ByteStride == 32U &&
                    gsPlan.VertexBindings[0].Bytes.size() == 6U * 32U &&
                    cache.VertexMisses == 1U && cache.VertexHits == 0U &&
                    gsPlan.ResolvedVertexShaderSource().find("pica_input0.x") != std::string_view::npos &&
                    gsPlan.ResolvedVertexShaderSource().find("pica_input1.x") != std::string_view::npos,
                "Point-mode GS draw plan layout or passthrough VS mismatch");

        const auto emitted = std::span<const uint8_t>(gsPlan.VertexBindings[0].Bytes);
        // Triangle 0 (winding = false): slots 0, 1, 2 -> base+c0, base+c1, base+c2
        Require(vecNear(readVec4(emitted, 0U * 32U), {2.0F, 3.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 1U * 32U), {3.0F, 3.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 2U * 32U), {2.0F, 4.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 0U * 32U + 16U), color),
                "Point-mode GS triangle 0 vertices mismatch");
        // Triangle 1 (winding = true): slots 1, 0, 2 -> base+c1, base+c3, base+c2
        Require(vecNear(readVec4(emitted, 3U * 32U), {3.0F, 3.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 4U * 32U), {3.0F, 4.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 5U * 32U), {2.0F, 4.0F, 0.5F, 1.0F}) &&
                    vecNear(readVec4(emitted, 4U * 32U + 16U), color),
                "Point-mode GS triangle 1 flipped winding mismatch");

        // Second identical draw hits the passthrough VS cache.
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan gsPlan2;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(sub, gsPlan2, &err, &cache) &&
                    cache.VertexHits == 1U && cache.VertexMisses == 1U &&
                    gsPlan2.VertexShader.StateKey == gsPlan.VertexShader.StateKey,
                "Point-mode GS passthrough VS did not hit shader cache");

        // Preparation-only plan succeeds without resource snapshots and shares vertex layout.
        auto prepSub = sub;
        prepSub.Resources.clear();
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan prepPlan;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanPipelinePlan(prepSub, prepPlan, &err, &cache) &&
                    prepPlan.VertexBindings.size() == 2U && prepPlan.VertexBindings[0].ByteStride == 32U &&
                    prepPlan.VertexBindings[0].Bytes.empty() &&
                    prepPlan.ResolvedVertexShaderSource() == gsPlan.ResolvedVertexShaderSource(),
                "GS preparation-only plan failed or diverged");

        // 2. Zero-emission GS falls back to one degenerate zero-w triangle.
        auto emptySub = sub;
        auto& emptyGs = emptySub.Packet.MutableGeometryShader();
        emptyGs.Program[0] = kOpEnd << 26U;
        emptyGs.ProgramWordCount = 1U;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan emptyPlan;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(emptySub, emptyPlan, &err, &cache) &&
                    emptyPlan.VertexCount == 3U && emptyPlan.VertexBindings[0].Bytes.size() == 3U * 32U &&
                    std::all_of(emptyPlan.VertexBindings[0].Bytes.begin(),
                                emptyPlan.VertexBindings[0].Bytes.end(),
                                [](uint8_t b) { return b == 0U; }),
                "Zero-emission GS did not produce a degenerate zero-w triangle");
    }

    // 3. FixedPrimitive mode: buffers 3 VS outputs into c[4..6] and emits 1 triangle.
    {
        Sm3dlNativeGame::Sm3dlPicaDrawSubmission sub;
        sub.Id = 701U;
        sub.Packet.Registers[0x04FU] = 1U;
        sub.Packet.Registers[0x050U] = 0x03020100U;
        sub.Packet.Registers[0x229U] = 2U;
        sub.Packet.Registers[0x251U] = 0U; // VsOutputCount = 1
        // Mode = 2 (FixedPrimitive), FixedVertexCount = 3 (bits 8..11 = 2), StartIndex = 4 (bits 16..23 = 4)
        sub.Packet.Registers[0x252U] = 2U | (2U << 8U) | (4U << 16U);
        sub.Packet.Registers[0x28AU] = 0U;
        sub.Packet.Registers[0x28DU] = 1U;
        sub.Packet.Registers[0x2BDU] = 1U;

        sub.Packet.VertexShader.Swizzles[0] = swizAll();
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        sub.Packet.VertexShader.Program[0] = f1(kOpMov, 0U, 0U, 0U, 0U);
        sub.Packet.VertexShader.Program[1] = kOpEnd << 26U;
        sub.Packet.VertexShader.ProgramWordCount = 2U;

        auto& gs = sub.Packet.MutableGeometryShader();
        gs.Swizzles[0] = swizAll();
        gs.SwizzleWordCount = 1U;
        gs.Program[0] = f1(kOpMov, 0U, 32U + 4U, 0U, 0U);
        gs.Program[1] = setEmit(0U, false, false);
        gs.Program[2] = kOpEmit << 26U;
        gs.Program[3] = f1(kOpMov, 0U, 32U + 5U, 0U, 0U);
        gs.Program[4] = setEmit(1U, false, false);
        gs.Program[5] = kOpEmit << 26U;
        gs.Program[6] = f1(kOpMov, 0U, 32U + 6U, 0U, 0U);
        gs.Program[7] = setEmit(2U, true, false);
        gs.Program[8] = kOpEmit << 26U;
        gs.Program[9] = kOpEnd << 26U;
        gs.ProgramWordCount = 10U;

        auto& st = sub.State;
        st.Topology = Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::GeometryShader;
        st.ShaderInterface.GeometryShaderEnabled = true;
        st.ShaderInterface.OutputMask = 1U;
        st.ShaderInterface.InputRegisterByAttribute[0] = 0U;
        st.VertexInput.Indexed = false;
        st.VertexInput.VertexCount = 3U;
        st.VertexInput.AttributeCount = 1U;
        st.VertexInput.Attributes[0] = {Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 4U, false};
        st.VertexInput.Loaders[0].ByteStride = 16U;
        st.VertexInput.Loaders[0].ComponentCount = 1U;
        st.VertexInput.Loaders[0].Components[0] = 0U;

        const std::array<std::array<float, 4>, 3> verts{{
            {-0.5F, -0.5F, 0.0F, 1.0F},
            {0.5F, -0.5F, 0.0F, 1.0F},
            {0.0F, 0.5F, 0.0F, 1.0F},
        }};
        Sm3dlNativeGame::Sm3dlPicaResourceSnapshot vtx;
        vtx.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::VertexLoader;
        vtx.Slot = 0U;
        vtx.Bytes.resize(sizeof(verts));
        std::memcpy(vtx.Bytes.data(), verts.data(), sizeof(verts));
        sub.Resources.push_back(vtx);

        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan fixedPlan;
        std::string err;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(sub, fixedPlan, &err),
                "FixedPrimitive GS draw plan failed: " + err);
        Require(fixedPlan.VertexCount == 3U && fixedPlan.VertexBindings[0].Bytes.size() == 48U,
                "FixedPrimitive GS emitted wrong vertex count");
        const auto emitted = std::span<const uint8_t>(fixedPlan.VertexBindings[0].Bytes);
        Require(vecNear(readVec4(emitted, 0U), verts[0]) &&
                    vecNear(readVec4(emitted, 16U), verts[1]) &&
                    vecNear(readVec4(emitted, 32U), verts[2]),
                "FixedPrimitive GS emitted wrong vertex values");
    }

    // 4. VariablePrimitive mode: index stream gives vertex count (2) then indices 0, 1;
    //    c0 receives count, c1 receives main vertex 0, c2 receives extra vertex 1.
    {
        Sm3dlNativeGame::Sm3dlPicaDrawSubmission sub;
        sub.Id = 702U;
        sub.Packet.Indexed = true;
        sub.Packet.Registers[0x04FU] = 1U;
        sub.Packet.Registers[0x050U] = 0x03020100U;
        sub.Packet.Registers[0x229U] = (1U << 31U) | 2U;
        sub.Packet.Registers[0x251U] = 0U; // VsOutputCount = 1
        sub.Packet.Registers[0x252U] = 1U; // Mode = VariablePrimitive
        sub.Packet.Registers[0x254U] = 0U; // VariableMainVertexCount = 1
        sub.Packet.Registers[0x28AU] = 0U;
        sub.Packet.Registers[0x28DU] = 1U;
        sub.Packet.Registers[0x2BDU] = 1U;

        sub.Packet.VertexShader.Swizzles[0] = swizAll();
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        sub.Packet.VertexShader.Program[0] = f1(kOpMov, 0U, 0U, 0U, 0U);
        sub.Packet.VertexShader.Program[1] = kOpEnd << 26U;
        sub.Packet.VertexShader.ProgramWordCount = 2U;

        auto& gs = sub.Packet.MutableGeometryShader();
        gs.Swizzles[0] = swizAll();
        gs.SwizzleWordCount = 1U;
        // Emit (c0, c1, c2) -> (count, v0, v1)
        gs.Program[0] = f1(kOpMov, 0U, 32U + 0U, 0U, 0U);
        gs.Program[1] = setEmit(0U, false, false);
        gs.Program[2] = kOpEmit << 26U;
        gs.Program[3] = f1(kOpMov, 0U, 32U + 1U, 0U, 0U);
        gs.Program[4] = setEmit(1U, false, false);
        gs.Program[5] = kOpEmit << 26U;
        gs.Program[6] = f1(kOpMov, 0U, 32U + 2U, 0U, 0U);
        gs.Program[7] = setEmit(2U, true, false);
        gs.Program[8] = kOpEmit << 26U;
        gs.Program[9] = kOpEnd << 26U;
        gs.ProgramWordCount = 10U;

        auto& st = sub.State;
        st.Topology = Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::GeometryShader;
        st.ShaderInterface.GeometryShaderEnabled = true;
        st.ShaderInterface.OutputMask = 1U;
        st.ShaderInterface.InputRegisterByAttribute[0] = 0U;
        st.VertexInput.Indexed = true;
        st.VertexInput.IndicesAre16Bit = false;
        st.VertexInput.VertexCount = 3U; // [count=2, idx=0, idx=1]
        st.VertexInput.AttributeCount = 1U;
        st.VertexInput.Attributes[0] = {Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 4U, false};
        st.VertexInput.Loaders[0].ByteStride = 16U;
        st.VertexInput.Loaders[0].ComponentCount = 1U;
        st.VertexInput.Loaders[0].Components[0] = 0U;

        Sm3dlNativeGame::Sm3dlPicaResourceSnapshot idx;
        idx.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::IndexBuffer;
        idx.Bytes = {2U, 0U, 1U};
        sub.Resources.push_back(idx);

        const std::array<std::array<float, 4>, 2> verts{{
            {1.0F, 2.0F, 3.0F, 1.0F},
            {4.0F, 5.0F, 6.0F, 1.0F},
        }};
        Sm3dlNativeGame::Sm3dlPicaResourceSnapshot vtx;
        vtx.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::VertexLoader;
        vtx.Slot = 0U;
        vtx.Bytes.resize(sizeof(verts));
        std::memcpy(vtx.Bytes.data(), verts.data(), sizeof(verts));
        sub.Resources.push_back(vtx);

        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan varPlan;
        std::string err;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(sub, varPlan, &err),
                "VariablePrimitive GS draw plan failed: " + err);
        Require(varPlan.VertexCount == 3U && varPlan.VertexBindings[0].Bytes.size() == 48U,
                "VariablePrimitive GS emitted wrong vertex count");
        const auto emitted = std::span<const uint8_t>(varPlan.VertexBindings[0].Bytes);
        Require(vecNear(readVec4(emitted, 0U), {2.0F, 2.0F, 2.0F, 2.0F}) &&
                    vecNear(readVec4(emitted, 16U), verts[0]) &&
                    vecNear(readVec4(emitted, 32U), verts[1]),
                "VariablePrimitive GS emitted wrong vertex values");
    }
}

} // namespace

int main() {
    // These cases sample the plain in-between interpolation: without the fps60 lead (half lead by
    // default since 2026-11-29, which moves the prepared transition's alpha) and without the weak
    // pairs rule (repeated draws paired by order no longer blend), both read once on first use.
    setenv("SM3DL_FPS60_LEAD", "0", 1);
    setenv("SM3DL_INTERP_WEAK_PAIRS", "0", 1);
    TestGeometryShaderLowering();
    TestPeriodicTextureInterpolationContract();
    TestPeriodicTextureTranslationSampling();
    TestGenericNw4cPeriodicTextureScroll();
    TestFactoredCmbUniformInterpolation();
    TestSharedActorPaletteMotion();
    Sm3dlNativeGame::Sm3dlPicaShaderState mutableShader;
    mutableShader.Program[0] = 0x88000000U;
    const uint64_t sharedProgramIdentity =
        mutableShader.Program.MutationIdentity();
    const auto shaderSnapshot = mutableShader;
    Require(shaderSnapshot.Program.MutationIdentity() ==
                sharedProgramIdentity &&
                shaderSnapshot.Program.Values()[0] == 0x88000000U,
            "PICA shader snapshot did not share immutable backing storage");
    mutableShader.Program[0] = 0x88000001U;
    Require(mutableShader.Program.MutationIdentity() !=
                sharedProgramIdentity &&
                mutableShader.Program.Values()[0] == 0x88000001U &&
                shaderSnapshot.Program.MutationIdentity() ==
                    sharedProgramIdentity &&
                shaderSnapshot.Program.Values()[0] == 0x88000000U,
            "PICA shader copy-on-write mutation changed an existing snapshot");

    Sm3dlNativeGame::Sm3dlPicaDrawSubmission submission;
    submission.Id = 9U;
    submission.MinimumVertexIndex = 2U;
    submission.MaximumVertexIndex = 5U;
    submission.Packet.Indexed = true;
    submission.Packet.CommandListAddress = 0x14001200U;
    submission.Packet.CommandListOffsetWords = 0x34U;
    submission.Packet.CompositionDomain =
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene;
    submission.Packet.Composition = {
        Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld,
        Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::NativeCmbDrawPass,
        0x0030F4D0U,
        0U,
    };
    auto roomPending = std::make_shared<Fast::Renderer3ds::RoomShadowShellScene>();
    roomPending->ScopeIdentity = 123;
    roomPending->Rooms.push_back({456, {}});
    submission.Packet.LightBinding.Mutable().RoomShadows = roomPending;
    submission.Packet.VertexShader.Program[0] = 0x88000000U;
    submission.Packet.VertexShader.ProgramWordCount = 1U;
    submission.Packet.VertexShader.SwizzleWordCount = 1U;
    submission.Packet.Registers[0x04F] = 1U;
    submission.Packet.Registers[0x050] = 0x03020100U;
    submission.Packet.Registers[0x2BD] = 1U;
    submission.Packet.DefaultAttributes[1] = {1.0F, 2.0F, 3.0F, 4.0F};

    auto& state = submission.State;
    state.VertexInput.Indexed = true;
    state.VertexInput.IndicesAre16Bit = false;
    state.VertexInput.VertexCount = 3U;
    state.VertexInput.AttributeCount = 2U;
    state.VertexInput.Attributes[0] = {
        Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 3U, false};
    state.VertexInput.Attributes[1] = {
        Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 4U, true};
    state.VertexInput.Loaders[0].ByteStride = 12U;
    state.VertexInput.Loaders[0].ComponentCount = 1U;
    state.VertexInput.Loaders[0].Components[0] = 0U;
    state.ShaderInterface.OutputMask = 1U;
    state.ShaderInterface.InputRegisterByAttribute[0] = 0U;
    state.ShaderInterface.InputRegisterByAttribute[1] = 2U;

    auto semanticState = state;
    semanticState.VertexInput.AttributeCount = 5U;
    semanticState.VertexInput.Attributes[1].ComponentCount = 3U;
    semanticState.VertexInput.Attributes[2].ComponentCount = 4U;
    semanticState.VertexInput.Attributes[3].ComponentCount = 2U;
    semanticState.VertexInput.Attributes[4].ComponentCount = 2U;
    semanticState.ShaderInterface.InputRegisterByAttribute[0] = 5U;
    semanticState.ShaderInterface.InputRegisterByAttribute[3] = 7U;
    semanticState.ShaderInterface.InputRegisterByAttribute[4] = 9U;
    const auto semantics =
        Sm3dlNativeGame::ResolveSm3dlCmbVertexSemanticLocations(
            semanticState);
    Require(semantics.Position == 5U && semantics.TexCoord0 == 7U,
            "CMB vertex semantics did not follow the PICA input map");

    Sm3dlNativeGame::Sm3dlPicaResourceSnapshot indices;
    indices.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::IndexBuffer;
    indices.Bytes = {2U, 5U, 3U};
    indices.ContentVersion = 11U;
    indices.ContentVersionAvailable = true;
    submission.Resources.push_back(indices);
    Sm3dlNativeGame::Sm3dlPicaResourceSnapshot vertices;
    vertices.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::VertexLoader;
    vertices.Slot = 0U;
    vertices.FirstElement = 2U;
    vertices.Bytes.resize(48U);
    vertices.ContentVersion = 12U;
    vertices.ContentVersionAvailable = true;
    submission.Resources.push_back(vertices);

    std::string error;
    Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache shaderCache;
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan plan;
    Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                submission, plan, &error, &shaderCache),
            error);
    Require(plan.LightBinding.RoomShadows == roomPending, "draw plan lost the room snapshot");
    Require(plan.SubmissionId == 9U && plan.CommandListAddress == 0x14001200U &&
                plan.CommandListOffsetWords == 0x34U && plan.Indexed &&
                plan.CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene &&
                plan.Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld &&
                plan.Composition.Provenance ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::
                        NativeCmbDrawPass &&
                plan.Composition.SourcePc == 0x0030F4D0U &&
                plan.Composition.NativeValue == 0U &&
                plan.BaseVertex == -2 && plan.VertexCount == 3U &&
                plan.IndexBytes == std::vector<uint8_t>({2U, 5U, 3U}) &&
                plan.VertexBindings.size() == 2U &&
                plan.VertexBindings[0].ByteStride == 12U &&
                plan.VertexBindings[0].ResolvedBytes().size() == 48U &&
                plan.VertexBindings[1].InputRate ==
                    Sm3dlNativeGame::Sm3dlPicaVertexInputRate::PerInstance &&
                plan.VertexBindings[1].ResolvedBytes().size() == 32U &&
                plan.VertexAttributes.size() == 16U &&
                plan.VertexAttributes[0].Binding == 0U &&
                plan.VertexAttributes[0].ComponentCount == 3U &&
                plan.VertexAttributes[1].Binding == 1U &&
                plan.VertexAttributes[1].ByteOffset == 0U &&
                plan.VertexAttributes[2].Binding == 1U &&
                plan.VertexAttributes[2].ByteOffset == 16U &&
                plan.GeometryIdentityAvailable && plan.GeometryIdentity != 0U &&
                plan.GeometryContentVersion != 0U &&
                plan.VertexShader.StateKey != 0U &&
                plan.FragmentShader.StateKey != 0U &&
                plan.VertexShader.SourceIdentity ==
                    Sm3dl::Renderer::IdentifyPicaShaderSource(
                        plan.ResolvedVertexShaderSource()) &&
                plan.FragmentShader.SourceIdentity ==
                    Sm3dl::Renderer::IdentifyPicaShaderSource(
                        plan.ResolvedFragmentShaderSource()) &&
                plan.VertexShader.TemporalProgram != nullptr &&
                plan.VertexShader.TemporalProgram->Hooks.ValidFor(
                    plan.ResolvedVertexShaderSource()) &&
                plan.FragmentShader.Hooks.ValidFor(
                    plan.ResolvedFragmentShaderSource()),
            "native PICA submission did not produce a complete Vulkan plan");

    {
        auto metadata = submission;
        metadata.Resources.clear();
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan prepared, rejectedDraw;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanPipelinePlan(metadata, prepared, &error), error);
        Require(!Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(metadata, rejectedDraw, &error),
                "pipeline preparation must not make resource-less draws executable");
        Require(prepared.ResolvedVertexShaderSource() == plan.ResolvedVertexShaderSource() &&
                prepared.ResolvedFragmentShaderSource() == plan.ResolvedFragmentShaderSource() &&
                prepared.VertexBindings.size() == plan.VertexBindings.size() &&
                prepared.VertexAttributes.size() == plan.VertexAttributes.size() &&
                prepared.IndexBytes.empty() && prepared.Textures.empty() &&
                prepared.VertexBindings[0].ResolvedBytes().empty() && !prepared.GeometryIdentityAvailable,
                "preparation must share live shaders/layout without copying geometry or textures");
        for (size_t i = 0; i < plan.VertexBindings.size(); ++i) {
            const auto& a = prepared.VertexBindings[i];
            const auto& b = plan.VertexBindings[i];
            Require(a.Binding == b.Binding && a.ByteStride == b.ByteStride && a.InputRate == b.InputRate,
                    "preparation/live vertex binding mismatch");
        }
        for (size_t i = 0; i < plan.VertexAttributes.size(); ++i) {
            const auto& a = prepared.VertexAttributes[i];
            const auto& b = plan.VertexAttributes[i];
            Require(a.Location == b.Location && a.Binding == b.Binding && a.Format == b.Format &&
                    a.ComponentCount == b.ComponentCount && a.ByteOffset == b.ByteOffset,
                    "preparation/live vertex attribute mismatch");
        }
        error.clear();
    }

    const std::string vertexSource(plan.ResolvedVertexShaderSource());
    const std::string fragmentSource(plan.ResolvedFragmentShaderSource());
    submission.Packet.VertexShader.BooleanUniforms[3] = true;
    submission.Packet.Registers[0x0C3U] = 0x44332211U;
    auto roomPublished = std::make_shared<Fast::Renderer3ds::RoomShadowShellScene>(*roomPending);
    submission.Packet.LightBinding.Mutable().RoomShadows = roomPublished;
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan cachedPlan;
    Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                submission, cachedPlan, &error, &shaderCache),
            error);
    Require(cachedPlan.LightBinding.RoomShadows == roomPublished,
            "shader cache reused an old room snapshot");
    Require(shaderCache.VertexHits == 1U &&
                shaderCache.VertexMisses == 1U &&
                shaderCache.FragmentHits == 1U &&
                shaderCache.FragmentMisses == 1U &&
                cachedPlan.ResolvedVertexShaderSource() == vertexSource &&
                cachedPlan.ResolvedFragmentShaderSource() == fragmentSource &&
                cachedPlan.VertexShader.SourceIdentity ==
                    plan.VertexShader.SourceIdentity &&
                cachedPlan.FragmentShader.SourceIdentity ==
                    plan.FragmentShader.SourceIdentity &&
                cachedPlan.VertexShader.TemporalProgram != nullptr &&
                cachedPlan.VertexShader.TemporalProgram->Hooks.ValidFor(
                    cachedPlan.ResolvedVertexShaderSource()) &&
                cachedPlan.FragmentShader.Hooks.ValidFor(
                    cachedPlan.ResolvedFragmentShaderSource()) &&
                (cachedPlan.VertexShader.Uniforms.BooleanMask & (1U << 3U)) !=
                    0U &&
                cachedPlan.FragmentShader.Uniforms.TevConstants[0][0] > 0.0F,
            "native PICA shader cache must retain dynamic uniforms");

    const uint64_t cachedProgramIdentity =
        submission.Packet.VertexShader.Program.MutationIdentity();
    const uint32_t unchangedProgramWord =
        submission.Packet.VertexShader.Program.Values()[0];
    submission.Packet.VertexShader.Program[0] = unchangedProgramWord;
    Require(submission.Packet.VertexShader.Program.MutationIdentity() !=
                cachedProgramIdentity,
            "PICA shader mutation did not invalidate structural identity");
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan invalidatedStructuralPlan;
    Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                submission, invalidatedStructuralPlan, &error, &shaderCache),
            error);
    Require(shaderCache.VertexStructuralStates.size() == 2U &&
                shaderCache.VertexHits == 2U &&
                shaderCache.VertexMisses == 1U &&
                invalidatedStructuralPlan.VertexShader.StateKey ==
                    cachedPlan.VertexShader.StateKey &&
                invalidatedStructuralPlan.CanonicalIdentity.VertexProgramId ==
                    cachedPlan.CanonicalIdentity.VertexProgramId,
            "PICA structural cache ignored mutation or changed canonical identity");

    {
        // Pooled-slab VertexPageL1 & FragmentPageL1 fast-path and invalidation.
        using RegArray = std::decay_t<decltype(submission.Packet.Registers)>;
        typename RegArray::Writer writer;
        auto flatRegs = submission.Packet.Registers.ToArray();
        uint32_t dirtyMask = 0U;
        auto pooledSub = submission;
        writer.SnapshotInto(flatRegs, dirtyMask, pooledSub.Packet.Registers);
        Require(pooledSub.Packet.Registers.ImmutableSlabId() != 0U,
                "pooled register writer must produce a non-zero immutable slab id");
        Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache pageCache;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan pooledPlanA;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                    pooledSub, pooledPlanA, &error, &pageCache),
                error);
        Require(pageCache.VertexMisses == 1U && pageCache.FragmentMisses == 1U,
                "pooled page cache cold build count mismatch");

        // Unrelated page mutation (page 16, register 0x203) keeps vertex/fragment
        // page slots unchanged and must hit LastVertexPage & LastFragmentPage.
        flatRegs[0x203U] ^= 0x10U;
        dirtyMask = 1U << (0x203U >> 5U);
        writer.SnapshotInto(flatRegs, dirtyMask, pooledSub.Packet.Registers);
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan pooledPlanB;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                    pooledSub, pooledPlanB, &error, &pageCache),
                error);
        Require(pageCache.VertexHits == 1U && pageCache.FragmentHits == 1U &&
                    pageCache.VertexStructuralStates.size() == 1U &&
                    pageCache.FragmentStructuralStates.size() == 1U &&
                    pooledPlanB.CanonicalIdentity.VertexProgramId ==
                        pooledPlanA.CanonicalIdentity.VertexProgramId &&
                    pooledPlanB.CanonicalIdentity.FragmentProgramId ==
                        pooledPlanA.CanonicalIdentity.FragmentProgramId,
                "pooled PageL1 did not hit on unrelated register mutation");

        // Structural fragment register mutation (TEV stage 0 color source in page 6)
        // allocates a new page-6 slot and must invalidate FragmentPageL1.
        flatRegs[0x0C0U] ^= 0x00000001U;
        dirtyMask = 1U << (0x0C0U >> 5U);
        writer.SnapshotInto(flatRegs, dirtyMask, pooledSub.Packet.Registers);
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan pooledPlanC;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                    pooledSub, pooledPlanC, &error, &pageCache),
                error);
        Require(pageCache.VertexHits == 2U && pageCache.FragmentMisses == 2U &&
                    pooledPlanC.CanonicalIdentity.FragmentProgramId !=
                        pooledPlanA.CanonicalIdentity.FragmentProgramId,
                "pooled FragmentPageL1 served stale shader after page-6 mutation");

        // StateFlags change on the same slab/page slots must invalidate FragmentPageL1.
        auto flagSub = pooledSub;
        flagSub.State.Texture2UsesCoordinate1 = !flagSub.State.Texture2UsesCoordinate1;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan pooledPlanFlags;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                    flagSub, pooledPlanFlags, &error, &pageCache),
                error);
        Require(pageCache.FragmentStructuralStates.size() == 3U,
                "pooled FragmentPageL1 ignored StateFlags change on identical pages");

        // Structural vertex register mutation (output map in page 2) allocates a
        // new page-2 slot and must invalidate VertexPageL1.
        flatRegs[0x050U] ^= 0x01000000U;
        dirtyMask = 1U << (0x050U >> 5U);
        writer.SnapshotInto(flatRegs, dirtyMask, pooledSub.Packet.Registers);
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan pooledPlanD;
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlan(
                    pooledSub, pooledPlanD, &error, &pageCache),
                error);
        Require(pageCache.VertexStructuralStates.size() == 2U &&
                    pooledPlanD.CanonicalIdentity.VertexProgramId !=
                        pooledPlanA.CanonicalIdentity.VertexProgramId,
                "pooled VertexPageL1 served stale shader after page-2 mutation");
    }

    {
        auto fullSub = submission;
        fullSub.State.VertexInput.Loaders[7].DataOffset = 0x40U;
        fullSub.State.VertexInput.Loaders[9].Components[3] = 2U;
        Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache fullCache;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan fullPlan(
            Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    fullSub, fullPlan, &error, &fullCache),
                error);

        Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache minCache;
        minCache.MinimalPlan = true;
        auto minSubCold = submission;
        minSubCold.State.VertexInput.Loaders[7].DataOffset = 0x40U;
        minSubCold.State.VertexInput.Loaders[9].Components[3] = 2U;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan minPlanCold(
            Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    minSubCold, minPlanCold, &error, &minCache),
                error);

        auto minSubWarm = submission;
        minSubWarm.State.VertexInput.Loaders[7].DataOffset = 0x40U;
        minSubWarm.State.VertexInput.Loaders[9].Components[3] = 2U;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan minPlanWarm(
            Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    minSubWarm, minPlanWarm, &error, &minCache),
                error);

        Require(minCache.FragmentHits == 1U &&
                    minPlanWarm.NonZeroLoaderMask == fullPlan.NonZeroLoaderMask &&
                    (minPlanWarm.NonZeroLoaderMask & (1U << 7U)) != 0U &&
                    (minPlanWarm.NonZeroLoaderMask & (1U << 9U)) != 0U &&
                    minPlanWarm.GeometryIdentity == fullPlan.GeometryIdentity &&
                    minPlanWarm.FragmentShader.StateKey ==
                        fullPlan.FragmentShader.StateKey &&
                    minPlanWarm.FragmentFeatures == fullPlan.FragmentFeatures &&
                    minPlanWarm.CanonicalIdentity.PipelineId == 0U &&
                    minPlanWarm.CanonicalIdentity.RasterStateId == 0U &&
                    minPlanWarm.FragmentShader.Hooks.SchemaVersion == 0U &&
                    Sm3dlNativeGame::ComputeSm3dlPicaVisualDrawIdentity(minPlanWarm) ==
                        Sm3dlNativeGame::ComputeSm3dlPicaVisualDrawIdentity(fullPlan),
                "MinimalPlan diverged in loader mask, features, or visual draw identity");

        // SkipTemporalProgram (native 60 Hz titles) omits TemporalProgram
        // construction while producing byte-identical vertex GLSL and keys.
        Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache skipTempCache;
        skipTempCache.MinimalPlan = true;
        skipTempCache.SkipTemporalProgram = true;
        auto skipTempSub = submission;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan skipTempPlan(
            Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
        Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    skipTempSub, skipTempPlan, &error, &skipTempCache),
                error);
        Require(skipTempPlan.VertexShader.TemporalProgram == nullptr &&
                    skipTempPlan.VertexShader.StateKey == fullPlan.VertexShader.StateKey &&
                    skipTempPlan.VertexShader.SourceIdentity == fullPlan.VertexShader.SourceIdentity &&
                    skipTempPlan.SharedVertexShaderSource != nullptr &&
                    fullPlan.SharedVertexShaderSource != nullptr &&
                    *skipTempPlan.SharedVertexShaderSource == *fullPlan.SharedVertexShaderSource,
                "SkipTemporalProgram diverged from full vertex shader output");

        // Warm PicaShaderStateKey -> {DkshKey, UsedBytes} lookup cache:
        // (a) Warm hit skips CPU GLSL string generation (0 shgen ns, empty GLSL source,
        //     prewarmed DKSH + uniform trim + stage flags populated, uber skipped).
        // (b) Strict v7 vs v8 dialect isolation (same stateKey never collides across dialects).
        // (c) Missing DKSH in pack safely falls back to full GLSL generation.
        {
            struct WarmLookupFixture {
                Fast::Deko3d::ShaderStateMapCache StateMap;
                std::unordered_set<uint64_t> ReadyDkshKeys;
                uint64_t LookupCalls = 0U;
            } fixture;

            const auto lookupCallback =
                [](Fast::Deko3d::ShaderStage stage, uint64_t stateKey,
                   uint16_t dialectFlags,
                   Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult&
                       outResult,
                   void* userData) noexcept -> bool {
                auto* f = static_cast<WarmLookupFixture*>(userData);
                ++f->LookupCalls;
                uint64_t dkshKey = 0U;
                uint32_t usedBytes = 0U;
                uint8_t stageFlags = 0U;
                if (!f->StateMap.Find(stage, stateKey, dialectFlags, dkshKey,
                                      usedBytes, stageFlags)) {
                    return false;
                }
                if (f->ReadyDkshKeys.count(dkshKey) == 0U) {
                    return false;
                }
                outResult = {dkshKey, usedBytes, stageFlags};
                return true;
            };

            constexpr uint64_t kWarmVertDksh = 0xA100000000000001ULL;
            constexpr uint64_t kWarmFragV7Dksh = 0xB700000000000007ULL;
            constexpr uint64_t kWarmFragV8Dksh = 0xB800000000000008ULL;
            constexpr uint32_t kWarmVertUsed = 1664U;
            constexpr uint32_t kWarmFragV7Used = 384U;
            constexpr uint32_t kWarmFragV8Used = 320U;
            const uint16_t vtxDialect = fullPlan.VertexShader.DialectFlags;
            const uint16_t fragV7Dialect = Fast::Deko3d::kShaderDialectFastMath;
            const uint16_t fragV8Dialect =
                Fast::Deko3d::kShaderDialectFastMath |
                Fast::Deko3d::kShaderDialectFastMathV8;
            const uint8_t expectedFragFlags =
                Fast::Deko3d::kShaderStageFlagPlainNoSideEffect;

            fixture.StateMap.Insert(
                Fast::Deko3d::ShaderStage::Vertex, fullPlan.VertexShader.StateKey,
                vtxDialect, kWarmVertDksh, kWarmVertUsed, 0U);
            fixture.StateMap.Insert(
                Fast::Deko3d::ShaderStage::Fragment, fullPlan.FragmentShader.StateKey,
                fragV7Dialect, kWarmFragV7Dksh, kWarmFragV7Used, expectedFragFlags);
            fixture.StateMap.Insert(
                Fast::Deko3d::ShaderStage::Fragment, fullPlan.FragmentShader.StateKey,
                fragV8Dialect, kWarmFragV8Dksh, kWarmFragV8Used,
                Fast::Deko3d::kShaderStageFlagNoDiscard |
                    Fast::Deko3d::kShaderStageFlagNoImageStore);
            fixture.ReadyDkshKeys.insert(kWarmVertDksh);
            fixture.ReadyDkshKeys.insert(kWarmFragV7Dksh);
            fixture.ReadyDkshKeys.insert(kWarmFragV8Dksh);

            // (a) Warm v7 lookup hits both stages with 0 GLSL generation calls.
            {
                Sm3dlNativeGame::TevExpressions::ScopedThreadLocalFastMathDialect v7Scope(
                    true, false);
                Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache warmCache;
                warmCache.MinimalPlan = true;
                warmCache.SkipTemporalProgram = true;
                warmCache.UberFragments = true;
                warmCache.WarmDkshLookup = lookupCallback;
                warmCache.WarmDkshLookupUserData = &fixture;

                const uint64_t shgenBefore =
                    Sm3dlNativeGame::GetSm3dlPicaShaderGenNanoseconds();
                auto warmSub = submission;
                Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan warmPlan(
                    Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
                Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                            warmSub, warmPlan, &error, &warmCache),
                        error);
                const uint64_t shgenAfter =
                    Sm3dlNativeGame::GetSm3dlPicaShaderGenNanoseconds();

                Require(shgenAfter == shgenBefore,
                        "warm shader_state_map hit must spend 0 ns in CPU GLSL generation");
                Require(warmCache.WarmDkshVertexHits == 1U &&
                            warmCache.WarmDkshFragmentHits == 1U &&
                            warmCache.VertexMisses == 0U &&
                            warmCache.FragmentMisses == 0U,
                        "warm hit counters must reflect 1 vertex + 1 fragment hit and 0 misses");
                Require(warmPlan.VertexShader.PrewarmedDkshKey == kWarmVertDksh &&
                            warmPlan.VertexShader.PrewarmedUsedUniformBytes == kWarmVertUsed &&
                            warmPlan.VertexShader.DialectFlags == vtxDialect &&
                            warmPlan.ResolvedVertexShaderSource().empty() &&
                            warmPlan.VertexShader.SourceIdentity.Available(),
                        "warm vertex stage must carry prewarmed DKSH key with empty GLSL source");
                Require(warmPlan.FragmentShader.PrewarmedDkshKey == kWarmFragV7Dksh &&
                            warmPlan.FragmentShader.PrewarmedUsedUniformBytes == kWarmFragV7Used &&
                            warmPlan.FragmentShader.DialectFlags == fragV7Dialect &&
                            warmPlan.FragmentShader.PrewarmedStageFlags == expectedFragFlags &&
                            warmPlan.ResolvedFragmentShaderSource().empty() &&
                            warmPlan.FragmentShader.SourceIdentity.Available() &&
                            warmPlan.SharedUberFragmentShaderSource == nullptr,
                        "warm fragment stage must carry prewarmed v7 DKSH key, empty GLSL, and skip uber");

                // Second draw hits structural cache with zero extra WarmDkshLookup calls.
                const uint64_t lookupsAfterFirst = fixture.LookupCalls;
                auto warmSub2 = submission;
                Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan warmPlan2(
                    Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
                Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                            warmSub2, warmPlan2, &error, &warmCache),
                        error);
                Require(fixture.LookupCalls == lookupsAfterFirst &&
                            warmPlan2.VertexShader.PrewarmedDkshKey == kWarmVertDksh &&
                            warmPlan2.FragmentShader.PrewarmedDkshKey == kWarmFragV7Dksh &&
                            warmPlan2.FragmentShader.PrewarmedStageFlags == expectedFragFlags,
                        "structural cache hit must preserve prewarmed DKSH fields without re-querying");
            }

            // (b) Switching dialect to v8 on the same stateKey resolves v8 DKSH (never collides with v7).
            {
                Sm3dlNativeGame::TevExpressions::ScopedThreadLocalFastMathDialect v8Scope(
                    true, true);
                Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache warmV8Cache;
                warmV8Cache.MinimalPlan = true;
                warmV8Cache.SkipTemporalProgram = true;
                warmV8Cache.WarmDkshLookup = lookupCallback;
                warmV8Cache.WarmDkshLookupUserData = &fixture;

                const uint64_t shgenBefore =
                    Sm3dlNativeGame::GetSm3dlPicaShaderGenNanoseconds();
                auto v8Sub = submission;
                Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan v8Plan(
                    Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
                Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                            v8Sub, v8Plan, &error, &warmV8Cache),
                        error);
                Require(Sm3dlNativeGame::GetSm3dlPicaShaderGenNanoseconds() == shgenBefore &&
                            v8Plan.FragmentShader.PrewarmedDkshKey == kWarmFragV8Dksh &&
                            v8Plan.FragmentShader.PrewarmedUsedUniformBytes == kWarmFragV8Used &&
                            v8Plan.FragmentShader.DialectFlags == fragV8Dialect &&
                            v8Plan.FragmentShader.PrewarmedDkshKey != kWarmFragV7Dksh,
                        "v8 warm lookup must resolve v8 DKSH cleanly without colliding with v7");
            }

            // (c) Missing DKSH in pack (evicted/invalidated) seamlessly falls back to full GLSL generation.
            {
                fixture.ReadyDkshKeys.erase(kWarmFragV8Dksh);
                Sm3dlNativeGame::TevExpressions::ScopedThreadLocalFastMathDialect v8Scope(
                    true, true);
                Sm3dlNativeGame::Sm3dlPicaVulkanShaderSourceCache fallbackCache;
                fallbackCache.MinimalPlan = true;
                fallbackCache.SkipTemporalProgram = true;
                fallbackCache.WarmDkshLookup = lookupCallback;
                fallbackCache.WarmDkshLookupUserData = &fixture;

                auto fbSub = submission;
                Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan fbPlan(
                    Sm3dlNativeGame::Sm3dlPicaUninitializedTag{});
                Require(Sm3dlNativeGame::BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                            fbSub, fbPlan, &error, &fallbackCache),
                        error);
                Require(fbPlan.VertexShader.PrewarmedDkshKey == kWarmVertDksh &&
                            fbPlan.FragmentShader.PrewarmedDkshKey == 0U &&
                            !fbPlan.ResolvedFragmentShaderSource().empty() &&
                            fbPlan.FragmentShader.DialectFlags == fragV8Dialect &&
                            fallbackCache.WarmDkshVertexHits == 1U &&
                            fallbackCache.WarmDkshFragmentHits == 0U &&
                            fallbackCache.FragmentMisses == 1U,
                        "missing fragment DKSH must seamlessly fall back to full GLSL generation");
            }
        }
    }

    auto consumingSubmission = submission;
    consumingSubmission.State.Textures[0].Enabled = true;
    consumingSubmission.State.Textures[0].Width = 16U;
    consumingSubmission.State.Textures[0].Height = 16U;
    consumingSubmission.State.Textures[0].MaxMipLevel = 1U;
    Sm3dlNativeGame::Sm3dlPicaResourceSnapshot texture;
    texture.Kind = Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture;
    texture.Slot = 0U;
    texture.Bytes.resize(1280U, 0x22U);
    std::fill_n(texture.Bytes.begin(), 1024U, 0x11U);
    const std::vector<uint8_t> expectedTextureBytes = texture.Bytes;
    const uint64_t expectedResourceHash = HashBytes(texture.Bytes);
    const uint64_t expectedBaseLevelHash =
        HashBytes(std::span<const uint8_t>(texture.Bytes).first(1024U));
    texture.ContentHash = expectedResourceHash;
    texture.ContentHashAvailable = true;
    consumingSubmission.Resources.push_back(texture);
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan consumingPlan;
    Require(Sm3dlNativeGame::
                BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    consumingSubmission, consumingPlan, &error,
                    &shaderCache),
            error);
    Require(consumingPlan.IndexBytes ==
                std::vector<uint8_t>({2U, 5U, 3U}) &&
                consumingPlan.VertexBindings[0].ResolvedBytes().size() == 48U &&
                consumingPlan.Textures.size() == 1U &&
                consumingPlan.Textures[0].NativeBytes ==
                    expectedTextureBytes &&
                consumingPlan.Textures[0].NativeContentHashAvailable &&
                consumingPlan.Textures[0].NativeContentHash ==
                    expectedResourceHash &&
                consumingPlan.Textures[0]
                    .NativeBaseLevelContentHashAvailable &&
                consumingPlan.Textures[0].NativeBaseLevelContentHash ==
                    expectedBaseLevelHash &&
                expectedResourceHash != expectedBaseLevelHash &&
                std::all_of(consumingSubmission.Resources.begin(),
                            consumingSubmission.Resources.end(),
                            [](const auto& resource) {
                                return resource.Bytes.empty();
                            }),
            "consuming Vulkan plan retained copied resource snapshots");

    Sm3dlNativeGame::Sm3dlPicaVulkanTextureBinding singleMipTexture;
    singleMipTexture.State.Enabled = true;
    singleMipTexture.State.Width = 8U;
    singleMipTexture.State.Height = 8U;
    singleMipTexture.NativeBytes.resize(256U, 0x5AU);
    singleMipTexture.NativeContentHash = 0x123456789ABCDEF0ULL;
    singleMipTexture.NativeContentHashAvailable = true;
    Require(Sm3dlNativeGame::ResolveSm3dlPicaTextureContentIdentity(
                singleMipTexture, &error) &&
                singleMipTexture.NativeBaseLevelContentHashAvailable &&
                singleMipTexture.NativeBaseLevelContentHash ==
                    singleMipTexture.NativeContentHash,
            "single-mip texture did not reuse its authoritative payload hash");

    plan.VertexShader.Uniforms.Floats[0][0] = 2.0F;
    plan.VertexShader.Uniforms.Floats[0x59U][0] = 12.0F;
    plan.FragmentShader.Uniforms.FogColor[0] = 0.2F;
    cachedPlan.VertexShader.Uniforms.Floats[0][0] = 6.0F;
    cachedPlan.VertexShader.Uniforms.Floats[0x59U][0] = 24.0F;
    cachedPlan.FragmentShader.Uniforms.FogColor[0] = 0.6F;
    WriteFloat(plan.VertexBindings[0].MutableBytes(), 0U, 2.0F);
    WriteFloat(cachedPlan.VertexBindings[0].MutableBytes(), 0U, 6.0F);
    WriteFloat(plan.VertexBindings[1].MutableBytes(), 16U, 10.0F);
    WriteFloat(cachedPlan.VertexBindings[1].MutableBytes(), 16U, 14.0F);
    auto& previousPoint = plan.LightBinding.Sources[0];
    previousPoint.Kind = Fast::Renderer3ds::PicaNativeLightSource::Type::Point;
    previousPoint.SourceIdentity = 1U;
    previousPoint.PositionWorld = {2.0F, 0.0F, 0.0F};
    previousPoint.Radius = 10.0F;
    cachedPlan.LightBinding = plan.LightBinding;
    cachedPlan.LightBinding.RoomShadows = roomPublished;
    cachedPlan.LightBinding.Sources[0].PositionWorld[0] = 6.0F;
    plan.LightBinding.Sources[1] = previousPoint;
    cachedPlan.LightBinding.Sources[1] = cachedPlan.LightBinding.Sources[0];
    cachedPlan.LightBinding.Sources[1].SourceIdentity = 2U;
    auto sceneBefore = std::make_shared<Fast::Renderer3ds::PicaScenePointLights>();
    sceneBefore->Count = 2;
    sceneBefore->Lights[0] = {11, {2,0,0}, {1,0,0}, 80, 0};
    sceneBefore->Lights[1] = {22, {8,0,0}, {0,1,0}, 40, 1};
    auto sceneAfter = std::make_shared<Fast::Renderer3ds::PicaScenePointLights>(*sceneBefore);
    std::swap(sceneAfter->Lights[0], sceneAfter->Lights[1]);
    sceneAfter->Lights[0].PositionWorld[0] = 12;
    sceneAfter->Lights[1].PositionWorld[0] = 6;
    sceneAfter->Lights[1].Radius = 0;
    plan.LightBinding.ScenePoints = sceneBefore;
    cachedPlan.LightBinding.ScenePoints = sceneAfter;
    auto directionsBefore = std::make_shared<Fast::Renderer3ds::PicaSceneDirectionalLights>();
    directionsBefore->Count = 2;
    directionsBefore->Lights[0] = {51, {0,1,0}, {1,0,0}};
    directionsBefore->Lights[1] = {52, {0,-1,0}, {0,0,1}};
    auto directionsAfter = std::make_shared<Fast::Renderer3ds::PicaSceneDirectionalLights>(*directionsBefore);
    std::swap(directionsAfter->Lights[0], directionsAfter->Lights[1]);
    directionsAfter->Lights[1].DirectionTowardSource = {1,0,0};
    directionsAfter->Lights[1].Color = {0,1,0};
    plan.LightBinding.SceneDirectionals = directionsBefore;
    cachedPlan.LightBinding.SceneDirectionals = directionsAfter;
    // Untransformed shaders (ProgramWords present, Hooks.Transform unavailable)
    // deliberately skip per-vertex blending; verify that guard first, then
    // attach a 3D ModelViewProjection3x4 transform hook (rows c8..c17, disjoint
    // from c0 and c0x59) so subsequent tests exercise full per-vertex blending.
    {
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan untransformedInterpolated;
        Require(Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    plan, cachedPlan, 0.5F, untransformedInterpolated) &&
                    ReadFloat(untransformedInterpolated.VertexBindings[0].Bytes, 0U) ==
                        6.0F &&
                    ReadFloat(untransformedInterpolated.VertexBindings[1].Bytes, 16U) ==
                        12.0F,
                "untransformed shader unexpectedly blended per-vertex attributes");
    }
    if (plan.VertexShader.TemporalProgram != nullptr) {
        auto transformedProgram =
            std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>(
                *plan.VertexShader.TemporalProgram);
        transformedProgram->Hooks.Transform.Operation =
            Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
        transformedProgram->Hooks.Transform.ProjectionFirstUniform = 8U;
        transformedProgram->Hooks.Transform.ProjectionRowCount = 4U;
        transformedProgram->Hooks.Transform.ViewFirstUniform = 12U;
        transformedProgram->Hooks.Transform.ViewRowCount = 3U;
        transformedProgram->Hooks.Transform.ModelFirstUniform = 15U;
        transformedProgram->Hooks.Transform.ModelRowCount = 3U;
        transformedProgram->Hooks.Transform.PositionInputRegister = 0U;
        transformedProgram->Hooks.Transform.NormalInputRegister = 1U;
        plan.VertexShader.TemporalProgram = transformedProgram;
        cachedPlan.VertexShader.TemporalProgram = transformedProgram;
    }
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan interpolated;
    Require(Sm3dlNativeGame::AreSm3dlPicaVisualDrawsCompatible(
                plan, cachedPlan) &&
                Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    plan, cachedPlan, 0.5F, interpolated),
            "compatible native PICA draws were not interpolated");
    Require(interpolated.VertexShader.Uniforms.Floats[0][0] == 4.0F &&
                interpolated.LightBinding.Sources[0].PositionWorld[0] == 4.0F &&
                interpolated.LightBinding.Sources[1].PositionWorld[0] == 6.0F &&
                interpolated.VertexShader.Uniforms.Floats[0x59U][0] ==
                    24.0F &&
                std::abs(interpolated.FragmentShader.Uniforms.FogColor[0] -
                         0.4F) < 0.00001F &&
                ReadFloat(interpolated.VertexBindings[0].Bytes, 0U) ==
                    4.0F &&
                ReadFloat(interpolated.VertexBindings[1].Bytes, 16U) ==
                    12.0F &&
                interpolated.VertexShader.Uniforms.BooleanMask ==
                    cachedPlan.VertexShader.Uniforms.BooleanMask,
            "visual interpolation did not separate continuous and discrete state");
    const auto points = interpolated.LightBinding.ScenePoints;
    Require(interpolated.LightBinding.RoomShadows == roomPublished,
            "interpolation dropped or blended the current room snapshot");
    Require(points && points->Lights[0].SourceIdentity == 22 &&
                points->Lights[0].PositionWorld[0] == 10 &&
                points->Lights[1].PositionWorld[0] == 4 && points->Lights[1].Radius == 40 &&
                sceneBefore->Lights[0].PositionWorld[0] == 2 && sceneAfter->Lights[1].Radius == 0,
            "scene lights interpolated by slot rather than owner, or changed a native snapshot");
    const auto directions = interpolated.LightBinding.SceneDirectionals;
    Require(directions && directions->Lights[0].SourceIdentity == 52 &&
                directions->Lights[0].DirectionTowardSource == directionsBefore->Lights[1].DirectionTowardSource &&
                directions->Lights[1].DirectionTowardSource == std::array<float, 3>{.5F,.5F,0} &&
                directions->Lights[1].Color == std::array<float, 3>{.5F,.5F,0},
            "native scene directions interpolated by selected slot instead of source identity");

    auto atlasPrevious = plan;
    auto atlasCurrent = cachedPlan;
    auto atlasProgram = std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>();
    auto& coordinate = atlasProgram->Hooks.TextureCoordinates[0];
    coordinate.Operation = Fast::Renderer3ds::PicaVertexTextureCoordinateOperation::CmbAffine;
    coordinate.SourceCount = 1;
    coordinate.Sources[0].InputRegister = atlasCurrent.VertexAttributes[0].Location;
    atlasPrevious.VertexShader.TemporalProgram = atlasProgram;
    atlasCurrent.VertexShader.TemporalProgram = atlasProgram;
    for (const float alpha : {0.0F, 1.0F / 3.0F, 0.5F, 2.0F / 3.0F, 1.0F}) {
        Require(Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    atlasPrevious, atlasCurrent, alpha, interpolated) &&
                    ReadFloat(interpolated.VertexBindings[0].ResolvedBytes(), 0U) == 6.0F &&
                    std::abs(ReadFloat(interpolated.VertexBindings[1].ResolvedBytes(), 16U) -
                             (10.0F + 4.0F * alpha)) < 0.00001F,
                "atlas selectors must remain native while geometry interpolates at x2/x3");
    }

    auto unsignedPrevious = plan;
    auto unsignedCurrent = cachedPlan;
    unsignedPrevious.VertexAttributes[0].Format =
        Sm3dlNativeGame::Sm3dlPicaVertexFormat::UnsignedByte;
    unsignedCurrent.VertexAttributes[0].Format =
        Sm3dlNativeGame::Sm3dlPicaVertexFormat::UnsignedByte;
    unsignedPrevious.VertexAttributes[0].ComponentCount = 1U;
    unsignedCurrent.VertexAttributes[0].ComponentCount = 1U;
    unsignedPrevious.VertexBindings[0].MutableBytes()[0] = 7U;
    unsignedCurrent.VertexBindings[0].MutableBytes()[0] = 19U;
    Require(Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                unsignedPrevious, unsignedCurrent, 0.5F, interpolated) &&
                interpolated.VertexBindings[0].Bytes[0] == 19U,
            "discrete unsigned vertex data was interpolated");

    Sm3dlNativeGame::Sm3dlPicaVisualFrameAccumulator accumulator;
    plan.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
    cachedPlan.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
    Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission fill;
    fill.StartPhysicalAddress = 0x18000000U;
    fill.EndPhysicalAddress = 0x18010000U;
    fill.Control = 1U;
    accumulator.Append(fill);
    accumulator.Append(plan);
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission transfer;
    transfer.CompletionId = 3U;
    transfer.InputPhysicalAddress = 0x18000000U;
    transfer.AfterDrawSubmissionId = plan.SubmissionId;
    accumulator.Append(transfer);
    auto previousFrame = accumulator.Finish(transfer);
    accumulator.Append(fill);
    accumulator.Append(cachedPlan);
    accumulator.Append(transfer);
    auto currentFrame = accumulator.Finish(transfer);
    Require(previousFrame.has_value() && currentFrame.has_value() &&
                previousFrame->Sequence == 1U &&
                currentFrame->Sequence == 2U &&
                accumulator.PendingDrawCount() == 0U,
            "native PICA visual frame boundaries were not retained");
    {
        // Two guest frames accumulated before the host selected the second:
        // one visual frame each, split at the earlier snapshot into a known
        // display framebuffer; a capture into another buffer stays in its frame.
        Sm3dlNativeGame::Sm3dlPicaVisualFrameAccumulator behind;
        auto first = plan;
        first.SubmissionId = 100U;
        auto second = cachedPlan;
        second.SubmissionId = 101U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission firstTop;
        firstTop.CompletionId = 10U;
        firstTop.InputPhysicalAddress = 0x18000000U;
        firstTop.OutputPhysicalAddress = 0x18460000U;
        firstTop.AfterDrawSubmissionId = first.SubmissionId;
        auto capture = firstTop;
        capture.CompletionId = 11U;
        capture.OutputPhysicalAddress = 0x18700000U;
        auto secondTop = firstTop;
        secondTop.CompletionId = 12U;
        secondTop.OutputPhysicalAddress = 0x184A0000U;
        secondTop.AfterDrawSubmissionId = second.SubmissionId;
        auto secondFill = fill;
        secondFill.BeforeDrawSubmissionId = second.SubmissionId;
        behind.Append(first);
        behind.Append(capture);
        behind.Append(firstTop);
        behind.Append(secondFill);
        behind.Append(second);
        behind.Append(secondTop);
        const std::array<uint32_t, 2> outputs{0x18460000U, 0x184A0000U};
        auto frames = behind.FinishFrames(secondTop, outputs);
        Require(frames.size() == 2U && frames[0].Draws.size() == 1U &&
                    frames[0].Draws[0].SubmissionId == first.SubmissionId &&
                    frames[0].TopTransfer.CompletionId == firstTop.CompletionId &&
                    frames[0].DisplayTransfers.size() == 2U && frames[0].MemoryFills.empty() &&
                    frames[1].Draws.size() == 1U &&
                    frames[1].Draws[0].SubmissionId == second.SubmissionId &&
                    frames[1].TopTransfer.CompletionId == secondTop.CompletionId &&
                    frames[1].DisplayTransfers.size() == 1U && frames[1].MemoryFills.size() == 1U &&
                    frames[1].Sequence == frames[0].Sequence + 1U &&
                    behind.PendingDrawCount() == 0U,
                "accumulated guest frames were not separated");
        behind.Append(first);
        behind.Append(capture);
        behind.Append(second);
        behind.Append(secondTop);
        frames = behind.FinishFrames(secondTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 2U,
                "a capture into a non-display buffer split a guest frame");
        behind.Append(first);
        behind.Append(firstTop);
        behind.Append(second);
        behind.Append(secondTop);
        frames = behind.FinishFrames(secondTop, {});
        Require(frames.size() == 1U && frames[0].Draws.size() == 2U,
                "a frame was split without known display framebuffers");

        // The guest drew its next frame before the host selected the first:
        // that work stays pending; the first frame's bottom-screen draw after
        // its top snapshot stays with it.
        auto bottom = cachedPlan;
        bottom.SubmissionId = 200U;
        bottom.State.Framebuffer.ColorPhysicalAddress = 0x18300000U;
        auto nextWorld = plan;
        nextWorld.SubmissionId = 201U;
        auto nextFill = fill;
        nextFill.BeforeDrawSubmissionId = nextWorld.SubmissionId;
        auto nextTop = secondTop;
        nextTop.CompletionId = 13U;
        nextTop.AfterDrawSubmissionId = nextWorld.SubmissionId;
        behind.Append(first);
        behind.Append(firstTop);
        behind.Append(bottom);
        behind.Append(nextFill);
        behind.Append(nextWorld);
        behind.Append(nextTop);
        frames = behind.FinishFrames(firstTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 2U &&
                    frames[0].Draws.back().SubmissionId == bottom.SubmissionId &&
                    frames[0].MemoryFills.empty() && frames[0].DisplayTransfers.size() == 1U &&
                    behind.PendingDrawCount() == 1U,
                "the guest's next frame was merged into the selected one");
        frames = behind.FinishFrames(nextTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 1U &&
                    frames[0].Draws[0].SubmissionId == nextWorld.SubmissionId &&
                    frames[0].MemoryFills.size() == 1U && frames[0].DisplayTransfers.size() == 1U &&
                    behind.PendingDrawCount() == 0U,
                "retained next-frame work was not closed with its own snapshot");

        // TopScreen draws the lower menu onto the upper target after the
        // upper snapshot. On a continuation canvas that work completes the
        // snapshot's frame, also an earlier one; the next frame still starts
        // at its first other draw into the source.
        Sm3dlNativeGame::Sm3dlPicaViewportState sceneCanvas;
        sceneCanvas.HalfWidth = 240.0F;
        sceneCanvas.HalfHeight = 200.0F;
        Sm3dlNativeGame::Sm3dlPicaViewportState menuCanvas = sceneCanvas;
        menuCanvas.CornerY = 40;
        menuCanvas.HalfHeight = 160.0F;
        const std::array<Sm3dlNativeGame::Sm3dlPicaViewportState, 1> continuation{menuCanvas};
        const auto sourceDraw = [&](uint64_t id, const Sm3dlNativeGame::Sm3dlPicaViewportState& viewport) {
            auto draw = cachedPlan;
            draw.SubmissionId = id;
            draw.State.Framebuffer.ColorPhysicalAddress = firstTop.InputPhysicalAddress;
            draw.State.Viewport = viewport;
            return draw;
        };
        const auto snapshot = [&](uint32_t completion, uint32_t output, uint64_t afterDraw) {
            auto transfer = firstTop;
            transfer.CompletionId = completion;
            transfer.OutputPhysicalAddress = output;
            transfer.AfterDrawSubmissionId = afterDraw;
            return transfer;
        };
        auto bottomSnapshot = snapshot(21U, 0x18800000U, 301U);
        bottomSnapshot.InputPhysicalAddress = 0x18300000U;
        const auto menuTop = snapshot(20U, outputs[0], 300U);
        const auto appendMenuFrame = [&]() {
            behind.Append(sourceDraw(300U, sceneCanvas));
            behind.Append(menuTop);
            behind.Append(sourceDraw(301U, menuCanvas));
            behind.Append(bottomSnapshot);
            behind.Append(sourceDraw(302U, sceneCanvas));
        };
        appendMenuFrame();
        frames = behind.FinishFrames(menuTop, outputs, continuation);
        Require(frames.size() == 1U && frames[0].Draws.size() == 2U &&
                    frames[0].Draws.back().SubmissionId == 301U &&
                    frames[0].DisplayTransfers.size() == 2U &&
                    behind.PendingDrawCount() == 1U,
                "a relocated menu drawn after the snapshot left its frame");
        behind.Append(snapshot(22U, outputs[1], 302U));
        frames = behind.FinishFrames(snapshot(22U, outputs[1], 302U), outputs, continuation);
        Require(frames.size() == 1U && frames[0].Draws.size() == 1U &&
                    frames[0].Draws[0].SubmissionId == 302U && behind.PendingDrawCount() == 0U,
                "the frame after a relocated menu did not start at its scene");
        appendMenuFrame();
        frames = behind.FinishFrames(menuTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 1U &&
                    behind.PendingDrawCount() == 2U,
                "without a continuation canvas a later source draw stayed in the frame");
        frames = behind.FinishFrames(snapshot(23U, outputs[1], 302U), outputs);
        Require(behind.PendingDrawCount() == 0U, "cannot drain the continuation fixture");
        // Two guest frames, each with its relocated menu, before the host
        // selects the second.
        behind.Append(sourceDraw(400U, sceneCanvas));
        behind.Append(snapshot(30U, outputs[0], 400U));
        behind.Append(sourceDraw(401U, menuCanvas));
        auto firstBottom = bottomSnapshot;
        firstBottom.CompletionId = 31U;
        firstBottom.AfterDrawSubmissionId = 401U;
        behind.Append(firstBottom);
        behind.Append(sourceDraw(402U, sceneCanvas));
        const auto secondMenuTop = snapshot(32U, outputs[1], 402U);
        behind.Append(secondMenuTop);
        behind.Append(sourceDraw(403U, menuCanvas));
        frames = behind.FinishFrames(secondMenuTop, outputs, continuation);
        Require(frames.size() == 2U && frames[0].Draws.size() == 2U &&
                    frames[0].Draws.back().SubmissionId == 401U &&
                    frames[0].DisplayTransfers.size() == 2U &&
                    frames[1].Draws.size() == 2U && frames[1].Draws[0].SubmissionId == 402U &&
                    frames[1].Draws.back().SubmissionId == 403U &&
                    behind.PendingDrawCount() == 0U,
                "an earlier guest frame lost its relocated menu");

        // Shared color render target across top (240x400) and bottom (240x320)
        // passes: top-first titles keep their trailing 240x320 bottom pass in
        // the same frame, while the next 240x400 top draw starts the next frame.
        {
            const auto sizedDraw = [&](uint64_t id, uint16_t width, uint16_t height) {
                auto draw = cachedPlan;
                draw.SubmissionId = id;
                draw.State.Framebuffer.ColorPhysicalAddress = firstTop.InputPhysicalAddress;
                draw.State.Framebuffer.Width = width;
                draw.State.Framebuffer.Height = height;
                return draw;
            };
            const auto sizedTransfer = [&](uint32_t completion, uint32_t output,
                                           uint64_t afterDraw, uint16_t width, uint16_t height) {
                auto transfer = firstTop;
                transfer.CompletionId = completion;
                transfer.OutputPhysicalAddress = output;
                transfer.AfterDrawSubmissionId = afterDraw;
                transfer.Transfer.InputSize =
                    static_cast<uint32_t>(width) | (static_cast<uint32_t>(height) << 16U);
                return transfer;
            };
            // Single frame with trailing bottom pass + started next frame.
            const auto t1 = sizedTransfer(40U, outputs[0], 500U, 240U, 400U);
            const auto b1 = sizedTransfer(41U, 0x18800000U, 501U, 240U, 320U);
            behind.Append(sizedDraw(500U, 240U, 400U));
            behind.Append(t1);
            behind.Append(sizedDraw(501U, 240U, 320U));
            behind.Append(b1);
            behind.Append(sizedDraw(502U, 240U, 400U));
            frames = behind.FinishFrames(t1, outputs);
            Require(frames.size() == 1U && frames[0].Draws.size() == 2U &&
                        frames[0].Draws[0].SubmissionId == 500U &&
                        frames[0].Draws[1].SubmissionId == 501U &&
                        frames[0].DisplayTransfers.size() == 2U &&
                        behind.PendingDrawCount() == 1U,
                    "top-first shared color target split trailing bottom pass into next frame");
            const auto t2 = sizedTransfer(42U, outputs[1], 502U, 240U, 400U);
            behind.Append(t2);
            frames = behind.FinishFrames(t2, outputs);
            Require(frames.size() == 1U && frames[0].Draws.size() == 1U &&
                        frames[0].Draws[0].SubmissionId == 502U &&
                        behind.PendingDrawCount() == 0U,
                    "next top-first frame did not start at its 240x400 draw");

            // Two accumulated top-first frames on the same shared color target.
            const auto s1 = sizedTransfer(50U, outputs[0], 600U, 240U, 400U);
            const auto sb1 = sizedTransfer(51U, 0x18800000U, 601U, 240U, 320U);
            const auto s2 = sizedTransfer(52U, outputs[1], 602U, 240U, 400U);
            const auto sb2 = sizedTransfer(53U, 0x18800000U, 603U, 240U, 320U);
            behind.Append(sizedDraw(600U, 240U, 400U));
            behind.Append(s1);
            behind.Append(sizedDraw(601U, 240U, 320U));
            behind.Append(sb1);
            behind.Append(sizedDraw(602U, 240U, 400U));
            behind.Append(s2);
            behind.Append(sizedDraw(603U, 240U, 320U));
            behind.Append(sb2);
            frames = behind.FinishFrames(s2, outputs);
            Require(frames.size() == 2U && frames[0].Draws.size() == 2U &&
                        frames[0].Draws[0].SubmissionId == 600U &&
                        frames[0].Draws[1].SubmissionId == 601U &&
                        frames[0].DisplayTransfers.size() == 2U &&
                        frames[1].Draws.size() == 2U &&
                        frames[1].Draws[0].SubmissionId == 602U &&
                        frames[1].Draws[1].SubmissionId == 603U &&
                        frames[1].DisplayTransfers.size() == 2U &&
                        behind.PendingDrawCount() == 0U,
                    "accumulated top-first shared target frames were not separated cleanly");

            // Bottom-first title sharing the same color target: a trailing
            // 240x320 bottom pass after the top snapshot starts the next frame.
            const auto bfB1 = sizedTransfer(60U, 0x18800000U, 700U, 240U, 320U);
            const auto bfT1 = sizedTransfer(61U, outputs[0], 701U, 240U, 400U);
            const auto bfB2 = sizedTransfer(62U, 0x18800000U, 702U, 240U, 320U);
            const auto bfT2 = sizedTransfer(63U, outputs[1], 703U, 240U, 400U);
            behind.Append(sizedDraw(700U, 240U, 320U));
            behind.Append(bfB1);
            behind.Append(sizedDraw(701U, 240U, 400U));
            behind.Append(bfT1);
            behind.Append(sizedDraw(702U, 240U, 320U));
            behind.Append(bfB2);
            frames = behind.FinishFrames(bfT1, outputs);
            Require(frames.size() == 1U && frames[0].Draws.size() == 2U &&
                        frames[0].Draws[0].SubmissionId == 700U &&
                        frames[0].Draws[1].SubmissionId == 701U &&
                        frames[0].DisplayTransfers.size() == 2U &&
                        behind.PendingDrawCount() == 1U,
                    "bottom-first shared target merged next frame bottom pass into current frame");
            behind.Append(sizedDraw(703U, 240U, 400U));
            behind.Append(bfT2);
            frames = behind.FinishFrames(bfT2, outputs);
            Require(frames.size() == 1U && frames[0].Draws.size() == 2U &&
                        frames[0].Draws[0].SubmissionId == 702U &&
                        frames[0].Draws[1].SubmissionId == 703U &&
                        behind.PendingDrawCount() == 0U,
                    "retained bottom-first next frame did not close cleanly");
        }
    }
    const auto transition =
        Sm3dlNativeGame::AnalyzeSm3dlPicaVisualTransition(
            *previousFrame, *currentFrame);
    Require(transition.PreviousDraws == 1U &&
                transition.CurrentDraws == 1U &&
                transition.MatchedDraws == 1U &&
                transition.ChangedContinuousDraws == 1U &&
                transition.ChangedPerInstanceVertexDraws == 1U &&
                transition.ChangedPerVertexDraws == 1U &&
                transition.AmbiguousPreviousDraws == 0U &&
                transition.AmbiguousCurrentDraws == 0U &&
                transition.TopTargetMatchedDraws == 1U &&
                transition.MatchedDrawCoverage == 1.0 &&
                transition.MedianNormalizedContinuousDelta > 0.6 &&
                transition.P90NormalizedContinuousDelta > 0.6,
            "native PICA visual transition coverage is incorrect");
    Sm3dlNativeGame::Sm3dlPicaVisualContinuityTracker continuity;
    auto smoothTransition = transition;
    smoothTransition.MedianNormalizedContinuousDelta = 0.2;
    Require(continuity.Accept(smoothTransition) &&
                continuity.CurrentThreshold() >= 0.5,
            "smooth native PICA transition was rejected");
    auto fastMotionTransition = transition;
    fastMotionTransition.MedianNormalizedContinuousDelta = 1.2;
    Require(continuity.Accept(fastMotionTransition),
            "structurally continuous native PICA motion was rejected");
    auto cutTransition = transition;
    cutTransition.PreviousDraws = 4U;
    cutTransition.CurrentDraws = 4U;
    cutTransition.MatchedDraws = 1U;
    cutTransition.MatchedDrawCoverage = 0.25;
    cutTransition.MedianNormalizedContinuousDelta = 1.2;
    Sm3dlNativeGame::Sm3dlPicaVisualContinuityTracker cutContinuity;
    Require(cutContinuity.Accept(smoothTransition) &&
                !cutContinuity.Accept(cutTransition) &&
                cutContinuity.Accept(smoothTransition),
            "native PICA structural discontinuity was interpolated or did not "
            "reset history");
    {
        auto before = *previousFrame, after = *previousFrame;
        before.Draws[0].Composition.Layer = Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld;
        auto program = std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>();
        before.Draws[0].VertexShader.TemporalProgram = program;
        auto& layout = program->Hooks.Transform;
        layout.Operation = Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
        layout.ProjectionFirstUniform = 8; layout.ProjectionRowCount = 4;
        layout.ViewFirstUniform = 16; layout.ViewRowCount = 3;
        layout.ModelFirstUniform = 20; layout.ModelRowCount = 3;
        layout.PositionInputRegister = 0; layout.NormalInputRegister = 1;
        auto& floats = before.Draws[0].VertexShader.Uniforms.Floats;
        for (auto& row : floats) row = {};
        floats[8] = {1,0,0,0}; floats[9] = {0,1,0,0};
        floats[10] = {0,0,-1.002F,-20.02F}; floats[11] = {0,0,-1,0};
        floats[16] = {1,0,0,0}; floats[17] = {0,1,0,0}; floats[18] = {0,0,1,0};
        floats[20] = {1,0,0,0}; floats[21] = {0,1,0,0}; floats[22] = {0,0,1,0};
        before.Draws[0].LightBinding.WorldToView = std::array<float, 16>{
            1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        after = before;
        auto& next = after.Draws[0].VertexShader.Uniforms.Floats;
        // The same static world point must map to the same displayed position
        // through the sampled geometry and its lighting/shadow transform.
        next[20] = {0,0,1,-11}; next[21] = {0,1,0,5}; next[22] = {-1,0,0,7};
        after.Draws[0].LightBinding.WorldToView = std::array<float, 16>{
            0,0,-1,0, 0,1,0,0, 1,0,0,0, -11,5,7,1};
        for (float alpha : {0.0F, 0.5F, 1.0F}) {
            Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan sampled;
            Require(Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                        before.Draws[0], after.Draws[0], alpha, sampled),
                    "static geometry could not be sampled");
            Require(sampled.LightBinding.WorldToView.has_value(), "sample lost its world/view anchor");
            const std::array<float, 4> worldPoint{3,5,7,1};
            for (size_t row = 0; row < 3; ++row) {
                float geometryPosition = 0, lightingPosition = 0;
                for (size_t column = 0; column < 4; ++column) {
                    geometryPosition += sampled.VertexShader.Uniforms.Floats[20 + row][column] * worldPoint[column];
                    lightingPosition += (*sampled.LightBinding.WorldToView)[column * 4 + row] * worldPoint[column];
                }
                Require(std::abs(geometryPosition - lightingPosition) < 1e-6F,
                        "interpolation detached lighting/shadows from static geometry");
            }
        }
        next = floats;
        after.Draws[0].LightBinding = before.Draws[0].LightBinding;
        next[16][3] = -2;
        auto camera = Fast::Renderer3ds::MeasurePicaCameraTemporalDelta(layout, floats, next);
        Require(camera && !camera->Discontinuous(), "ordinary camera translation was rejected");
        next[16] = {-1,0,0,0}; next[18] = {0,0,-1,0};
        const auto sameSceneCut = Sm3dlNativeGame::AnalyzeSm3dlPicaVisualTransition(before, after);
        Sm3dlNativeGame::Sm3dlPicaVisualContinuityTracker cameraTracker;
        Require(sameSceneCut.MatchedDrawCoverage == 1 && sameSceneCut.CameraDiscontinuousDraws == 1 &&
                    !cameraTracker.Accept(sameSceneCut), "same-geometry camera cut was interpolated");
        next = floats;
        next[16][3] = -5000;
        camera = Fast::Renderer3ds::MeasurePicaCameraTemporalDelta(layout, floats, next);
        Require(camera && camera->Discontinuous(), "pure translation camera cut was missed");
        next = floats;
        next[20][3] = -5000;
        camera = Fast::Renderer3ds::MeasurePicaCameraTemporalDelta(layout, floats, next);
        Require(camera && !camera->Discontinuous(), "actor transform was mistaken for a camera cut");
        camera = Fast::Renderer3ds::MeasurePicaRigidViewTemporalDelta(layout, floats, next);
        Require(camera && camera->Discontinuous(), "precomposed rigid view cut was missed");
        next = floats;
        next[20] = {-1,0,0,0}; next[22] = {0,0,-1,0};
        const auto precomposedCut = Sm3dlNativeGame::AnalyzeSm3dlPicaVisualTransition(before, after);
        Require(precomposedCut.CameraDiscontinuousDraws == 1 && !cameraTracker.Accept(precomposedCut),
                "camera precomposed in model rows was not consumed");
        auto isolatedObject = smoothTransition;
        isolatedObject.CameraMatchedDraws = 12;
        isolatedObject.CameraDiscontinuousDraws = 1;
        Require(cameraTracker.Accept(isolatedObject), "one rigid actor reset the whole camera history");
        // Wave 20: after a hit-stop freeze fills continuity history with zero
        // deltas, character invincibility blinking drops draw coverage below
        // 0.85 while movement resumes, yet the 3D camera stays continuous.
        {
            Sm3dlNativeGame::Sm3dlPicaVisualContinuityTracker blinkTracker;
            Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats frozen{};
            frozen.TopTargetMatchedDraws = 40;
            frozen.MatchedDrawCoverage = 1.0;
            frozen.MedianNormalizedContinuousDelta = 0.0;
            frozen.CameraMatchedDraws = 20;
            frozen.CameraDiscontinuousDraws = 0;
            for (int i = 0; i < 20; ++i) {
                Require(blinkTracker.Accept(frozen), "frozen hit-stop frame rejected");
            }
            Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats blinkResume = frozen;
            blinkResume.MatchedDrawCoverage = 0.72;
            blinkResume.MedianNormalizedContinuousDelta = 1.5;
            Require(blinkTracker.Accept(blinkResume),
                    "invincibility blink with continuous 3D camera must not trigger scene-cut discontinuity");
            Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats particleBurst = frozen;
            particleBurst.MatchedDrawCoverage = 0.42;
            particleBurst.OpaqueMatchedDrawCoverage = 0.92;
            particleBurst.MedianNormalizedContinuousDelta = 2.0;
            Require(blinkTracker.Accept(particleBurst),
                    "boss-stomp particle burst with continuous camera and opaque world must not trigger scene-cut discontinuity");
            Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats trueSwap = frozen;
            trueSwap.MatchedDrawCoverage = 0.30;
            trueSwap.MedianNormalizedContinuousDelta = 2.0;
            Require(!blinkTracker.Accept(trueSwap),
                    "severe full-scene swap (<50% coverage) must still reject");
            Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats opaqueSwap = frozen;
            opaqueSwap.MatchedDrawCoverage = 0.30;
            opaqueSwap.OpaqueMatchedDrawCoverage = 0.25;
            opaqueSwap.MedianNormalizedContinuousDelta = 2.0;
            Require(!blinkTracker.Accept(opaqueSwap),
                    "severe full-scene swap with low opaque coverage must still reject");
        }
        next = floats;
        next[16][3] = 1;
        floats[16][3] = -1;
        camera = Fast::Renderer3ds::MeasurePicaCameraTemporalDelta(layout, floats, next);
        Require(camera && !camera->Discontinuous(), "crossing the origin caused a false camera cut");
        floats[16][3] = 0;
        next = floats;
        next[16][3] = -5000;
        const auto fullScale = Fast::Renderer3ds::MeasurePicaRigidViewTemporalDelta(layout, floats, next);
        for (size_t row = 20; row < 23; ++row)
            for (size_t col = 0; col < 3; ++col) { floats[row][col] *= 0.01F; next[row][col] *= 0.01F; }
        const auto smallScale = Fast::Renderer3ds::MeasurePicaRigidViewTemporalDelta(layout, floats, next);
        Require(fullScale && smallScale && std::abs(fullScale->NearPlaneTravel-smallScale->NearPlaneTravel) < 0.01,
                "camera cut policy depends on asset model scale");
        next = floats;
        next[16][0] = 0;
        Require(!Fast::Renderer3ds::MeasurePicaCameraTemporalDelta(layout, floats, next),
                "singular view matrix was accepted");
    }
    Sm3dlNativeGame::Sm3dlPicaVisualFrameSample sample;
    Require(Sm3dlNativeGame::SampleSm3dlPicaVisualFrame(
                *previousFrame, *currentFrame, 0.5F, sample) &&
                sample.Draws.size() == 1U && sample.MatchedDraws == 1U &&
                sample.InterpolatedDraws == 1U &&
                sample.InterpolatedPerInstanceVertexDraws == 1U &&
                sample.InterpolatedPerVertexDraws == 1U &&
                sample.MemoryFills.size() == 1U &&
                sample.DisplayTransfers.size() == 1U,
            "native PICA full-frame visual sample is incorrect");
    Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats combinedTransition;
    Sm3dlNativeGame::Sm3dlPicaVisualFrameSample combinedSample;
    Require(Sm3dlNativeGame::AnalyzeAndSampleSm3dlPicaVisualFrame(*previousFrame, *currentFrame, 0.5F,
                                                                  combinedTransition, combinedSample) &&
                combinedTransition.MatchedDraws == transition.MatchedDraws &&
                combinedTransition.ChangedContinuousDraws == transition.ChangedContinuousDraws &&
                combinedTransition.ChangedPerVertexDraws == transition.ChangedPerVertexDraws &&
                combinedSample.MatchedDraws == sample.MatchedDraws &&
                combinedSample.InterpolatedDraws == sample.InterpolatedDraws &&
                combinedSample.Draws[0].VertexShader.Uniforms.Floats[0][0] ==
                    sample.Draws[0].VertexShader.Uniforms.Floats[0][0],
            "combined native PICA analysis changed transition or sample semantics");
    Sm3dlNativeGame::Sm3dlPicaVisualTransitionStats viewTransition;
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample viewSample;
    Require(Sm3dlNativeGame::AnalyzeAndSampleSm3dlPicaVisualFrameView(*previousFrame, *currentFrame, 0.5F,
                                                                      viewTransition, viewSample) &&
                viewSample.Draws.size() == 1U && viewSample.Draws[0].BasePlan == &currentFrame->Draws[0] &&
                viewSample.InterpolatedDraws == sample.InterpolatedDraws &&
                viewSample.Draws[0].VertexUniforms.has_value() &&
                viewSample.Draws[0].LightBinding.has_value() &&
                viewSample.Draws[0].LightBinding->Sources[0].PositionWorld[0] == 4.0F &&
                viewSample.Draws[0].LightBinding->ScenePoints &&
                viewSample.Draws[0].LightBinding->ScenePoints->Lights[0].PositionWorld[0] == 10 &&
                viewSample.Draws[0].VertexUniforms->Floats[0][0] ==
                    sample.Draws[0].VertexShader.Uniforms.Floats[0][0] &&
                viewSample.Draws[0].HasVertexBindingOverrides &&
                viewSample.Draws[0].VertexBindings.size() == sample.Draws[0].VertexBindings.size() &&
                viewSample.Draws[0].VertexBindings[0].Bytes == sample.Draws[0].VertexBindings[0].Bytes,
            "non-owning native PICA visual sample changed interpolation semantics");

    Sm3dlNativeGame::Sm3dlPicaPreparedVisualTransition preparedTransition;
    Sm3dlNativeGame::Sm3dlPicaVisualInterpolationTiming preparedTiming;
    Require(preparedTransition.Prepare(*previousFrame, *currentFrame,
                                       &preparedTiming) &&
                preparedTransition.Ready() &&
                preparedTransition.Stats().MatchedDraws ==
                    transition.MatchedDraws,
            "prepared visual transition did not retain its analysis");
    const uint64_t preparedMatchingNanoseconds =
        preparedTiming.MatchingNanoseconds;
    const uint64_t preparedAnalysisNanoseconds =
        preparedTiming.AnalysisNanoseconds;
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample x3FirstSample;
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample x3SecondSample;
    Require(preparedTransition.Sample(*previousFrame, *currentFrame,
                                      1.0F / 3.0F, x3FirstSample,
                                      &preparedTiming) &&
                preparedTransition.Sample(*previousFrame, *currentFrame,
                                          2.0F / 3.0F, x3SecondSample,
                                          &preparedTiming) &&
                preparedTiming.MatchingNanoseconds ==
                    preparedMatchingNanoseconds &&
                preparedTiming.AnalysisNanoseconds ==
                    preparedAnalysisNanoseconds &&
                x3FirstSample.InterpolatedDraws == 1U &&
                x3SecondSample.InterpolatedDraws == 1U &&
                x3FirstSample.Draws[0].VertexUniforms.has_value() &&
                x3SecondSample.Draws[0].VertexUniforms.has_value() &&
                x3FirstSample.Draws[0].VertexUniforms->Floats[0][0] <
                    x3SecondSample.Draws[0].VertexUniforms->Floats[0][0],
            "x3 visual samples repeated matching or lost temporal order");
    preparedTransition.Reset();
    Require(!preparedTransition.Ready(),
            "prepared visual transition reset retained stale state");

    cachedPlan.CommandListOffsetWords += 1U;
    Require(Sm3dlNativeGame::AreSm3dlPicaVisualDrawsCompatible(
                plan, cachedPlan),
            "volatile native command-list storage broke draw identity");
    cachedPlan.State.VertexInput.Loaders[0].PhysicalAddress += 0x40U;
    cachedPlan.State.VertexInput.PhysicalBaseAddress += 0x40U;
    cachedPlan.State.VertexInput.IndexPhysicalAddress += 0x40U;
    Require(Sm3dlNativeGame::AreSm3dlPicaVisualDrawsCompatible(
                plan, cachedPlan) &&
                Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    plan, cachedPlan, 0.5F, interpolated),
            "rotating native buffer addresses broke structural identity");

    auto repeatedPreviousA = plan;
    auto repeatedPreviousB = plan;
    auto repeatedCurrentA = plan;
    auto repeatedCurrentB = plan;
    repeatedPreviousA.VertexShader.Uniforms.Floats[0][0] = 2.0F;
    repeatedPreviousB.VertexShader.Uniforms.Floats[0][0] = 20.0F;
    repeatedCurrentA.VertexShader.Uniforms.Floats[0][0] = 6.0F;
    repeatedCurrentB.VertexShader.Uniforms.Floats[0][0] = 28.0F;
    Sm3dlNativeGame::Sm3dlPicaVisualFrame repeatedPreviousFrame;
    repeatedPreviousFrame.TopTransfer = transfer;
    repeatedPreviousFrame.Draws = {repeatedPreviousA, repeatedPreviousB};
    Sm3dlNativeGame::Sm3dlPicaVisualFrame repeatedCurrentFrame;
    repeatedCurrentFrame.TopTransfer = transfer;
    repeatedCurrentFrame.Draws = {repeatedCurrentA, repeatedCurrentB};
    Sm3dlNativeGame::Sm3dlPicaVisualFrameSample repeatedSample;
    Require(Sm3dlNativeGame::SampleSm3dlPicaVisualFrame(
                repeatedPreviousFrame, repeatedCurrentFrame, 0.5F,
                repeatedSample) &&
                repeatedSample.MatchedDraws == 2U &&
                repeatedSample.StrictUniqueMatchedDraws == 0U &&
                repeatedSample.StrictOrdinalMatchedDraws == 2U &&
                repeatedSample.StructuralOrdinalMatchedDraws == 0U &&
                repeatedSample.Draws[0]
                        .VertexShader.Uniforms.Floats[0][0] == 4.0F &&
                repeatedSample.Draws[1]
                        .VertexShader.Uniforms.Floats[0][0] == 24.0F,
            "repeated native draws were not paired by stable occurrence");

    auto relocatedCurrentA = repeatedCurrentA;
    auto relocatedCurrentB = repeatedCurrentB;
    for (auto* relocated : {&relocatedCurrentA, &relocatedCurrentB}) {
        relocated->State.VertexInput.PhysicalBaseAddress += 0x200U;
        relocated->State.VertexInput.IndexPhysicalAddress += 0x200U;
        relocated->State.VertexInput.Loaders[0].PhysicalAddress += 0x200U;
        for (auto& texture : relocated->Textures) {
            texture.State.PhysicalAddress += 0x400U;
        }
    }
    repeatedCurrentFrame.Draws = {relocatedCurrentA, relocatedCurrentB};
    Require(Sm3dlNativeGame::SampleSm3dlPicaVisualFrame(
                repeatedPreviousFrame, repeatedCurrentFrame, 0.5F,
                repeatedSample) &&
                repeatedSample.MatchedDraws == 2U &&
                repeatedSample.StrictUniqueMatchedDraws == 0U &&
                repeatedSample.StrictOrdinalMatchedDraws == 0U &&
                repeatedSample.StructuralOrdinalMatchedDraws == 2U &&
                repeatedSample.Draws[0]
                        .VertexShader.Uniforms.Floats[0][0] == 4.0F &&
                repeatedSample.Draws[1]
                        .VertexShader.Uniforms.Floats[0][0] == 24.0F,
            "relocated repeated native draws lost visual interpolation");

    auto newlyVisibleDraw = relocatedCurrentB;
    newlyVisibleDraw.VertexShader.Uniforms.Floats[0][0] = 100.0F;
    repeatedCurrentFrame.Draws.push_back(newlyVisibleDraw);
    const auto changedCardinality =
        Sm3dlNativeGame::AnalyzeSm3dlPicaVisualTransition(
            repeatedPreviousFrame, repeatedCurrentFrame);
    Require(changedCardinality.MatchedDraws == 2U &&
                changedCardinality.StructuralOrdinalMatchedDraws == 2U &&
                changedCardinality.UnmatchedPreviousDraws == 0U &&
                changedCardinality.UnmatchedCurrentDraws == 1U,
            "changed draw cardinality interrupted stable occurrences");

    auto incompatibleGeometry = relocatedCurrentA;
    incompatibleGeometry.VertexCount += 1U;
    Require(!Sm3dlNativeGame::AreSm3dlPicaVisualDrawsCompatible(
                plan, incompatibleGeometry) &&
                !Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    plan, incompatibleGeometry, 0.5F, interpolated),
            "different native pipeline layout was treated as one visual draw");

    auto uiDomainDraw = plan;
    uiDomainDraw.CompositionDomain =
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui;
    Require(!Sm3dlNativeGame::AreSm3dlPicaVisualDrawsCompatible(
                plan, uiDomainDraw) &&
                !Sm3dlNativeGame::InterpolateSm3dlPicaVisualDraw(
                    plan, uiDomainDraw, 0.5F, interpolated),
            "scene and UI draws shared one interpolation identity");

    auto changedNativeGeometry = relocatedCurrentA;
    changedNativeGeometry.IndexBytes[0] ^= 1U;
    changedNativeGeometry.IndexContentVersionAvailable = false;
    changedNativeGeometry.GeometryIdentityAvailable = false;
    repeatedPreviousFrame.Draws = {repeatedPreviousA};
    repeatedCurrentFrame.Draws = {changedNativeGeometry};
    Require(Sm3dlNativeGame::SampleSm3dlPicaVisualFrame(
                repeatedPreviousFrame, repeatedCurrentFrame, 0.5F,
                repeatedSample) &&
                repeatedSample.PipelineOrdinalMatchedDraws == 1U &&
                repeatedSample.Draws[0].IndexBytes ==
                    changedNativeGeometry.IndexBytes,
            "discrete native geometry change blocked continuous transforms");

    std::cout << "sm3dl_native_pica_vulkan_plan_tests: ok\n";
    return 0;
}
