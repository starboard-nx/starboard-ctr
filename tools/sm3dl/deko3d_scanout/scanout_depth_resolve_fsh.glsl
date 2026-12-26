#version 460
// 2DMS -> 2D hardware depth resolve fragment shader for deko3d.
// Copies sample 0 from an uncompressed Z24S8 2DMS depth surface into the
// paired 1x Z24S8 depth attachment so half-res Depth AO and depth-attenuated
// CAS run seamlessly alongside hardware 2x/4x/8x MSAA on Tegra X1.
layout(binding = 0) uniform sampler2DMS pica_depth_ms;

void main() {
    gl_FragDepth = texelFetch(pica_depth_ms, ivec2(gl_FragCoord.xy), 0).r;
}
