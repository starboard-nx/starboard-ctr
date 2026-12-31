#!/usr/bin/env python3
"""Compiles the deko3d scanout shaders with uam and generates the header
runtime/three_ds_recomp/src/fast/backends/gfx_deko3d_scanout_dksh.h.

Usage: python3 tools/sm3dl/deko3d_scanout/gen.py [--uam /opt/devkitpro/tools/bin/uam]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runtime/three_ds_recomp/src/fast/backends/gfx_deko3d_scanout_dksh.h"


def compile_stage(uam, stage, source, workdir, out_name=None, defines=None):
    stem = out_name if out_name is not None else source.stem
    src_path = source
    if defines:
        text = source.read_text()
        lines = text.splitlines(keepends=True)
        define_lines = [f"#define {k} {v}\n" for k, v in defines.items()]
        if lines and lines[0].startswith("#version"):
            lines = [lines[0]] + define_lines + lines[1:]
        else:
            lines = define_lines + lines
        src_path = Path(workdir) / (stem + ".glsl")
        src_path.write_text("".join(lines))
    out = Path(workdir) / (stem + ".dksh")
    subprocess.run([uam, "-s", stage, "-o", str(out), str(src_path)], check=True)
    return out.read_bytes()


def array(name, data):
    lines = [f"inline constexpr uint8_t {name}[{len(data)}] = {{"]
    for i in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
    lines.append("};")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uam", default="/opt/devkitpro/tools/bin/uam")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out_path = Path(args.out)
    with tempfile.TemporaryDirectory() as workdir:
        vsh = compile_stage(args.uam, "vert", HERE / "scanout_vsh.glsl", workdir)
        fsh = compile_stage(args.uam, "frag", HERE / "scanout_fsh.glsl", workdir)
        fxaa = compile_stage(args.uam, "frag", HERE / "scanout_fxaa_fsh.glsl", workdir)
        depth = compile_stage(args.uam, "frag", HERE / "depthonly_fsh.glsl", workdir)
        round_fsh = compile_stage(args.uam, "frag", HERE / "scanout_round_fsh.glsl", workdir)
        post = compile_stage(args.uam, "frag", HERE / "scanout_post_fsh.glsl", workdir)
        ao = compile_stage(args.uam, "frag", HERE / "scanout_ao_fsh.glsl", workdir)
        bloom_down_vsh = compile_stage(args.uam, "vert", HERE / "scanout_bloom_down_vsh.glsl", workdir)
        bloom_down_msaa_vsh = compile_stage(args.uam, "vert", HERE / "scanout_bloom_down_msaa_vsh.glsl", workdir)
        bloom_down = compile_stage(args.uam, "frag", HERE / "scanout_bloom_down_fsh.glsl", workdir)
        bloom_down_msaa = compile_stage(args.uam, "frag", HERE / "scanout_bloom_down_msaa_fsh.glsl", workdir)
        bloom_blur = compile_stage(args.uam, "frag", HERE / "scanout_bloom_blur_fsh.glsl", workdir)
        xbrz_freescale = compile_stage(args.uam, "frag", HERE / "scanout_xbrz_freescale_fsh.glsl", workdir)
        art_upscale = compile_stage(args.uam, "frag", HERE / "scanout_art_upscale_fsh.glsl", workdir)
        depth_resolve = compile_stage(args.uam, "frag", HERE / "scanout_depth_resolve_fsh.glsl", workdir)
        color_resolve = compile_stage(args.uam, "frag", HERE / "scanout_color_resolve_fsh.glsl", workdir)
        direct_copy_msaa = compile_stage(args.uam, "frag", HERE / "scanout_direct_copy_msaa_fsh.glsl", workdir)
        ao_msaa = compile_stage(args.uam, "frag", HERE / "scanout_ao_msaa_fsh.glsl", workdir)
        post_msaa = compile_stage(args.uam, "frag", HERE / "scanout_post_msaa_fsh.glsl", workdir)
        post_msaa_lean = compile_stage(args.uam, "frag", HERE / "scanout_post_msaa_lean_fsh.glsl", workdir)
        post_msaa_fast_nogi_vib = compile_stage(
            args.uam, "frag", HERE / "scanout_post_msaa_lean_fsh.glsl", workdir,
            out_name="scanout_post_msaa_fast_nogi_vib_fsh",
            defines={
                "POST_MSAA_ENABLE_GI": 0,
                "POST_MSAA_GRADE_VIB_ONLY": 1,
            },
        )
        resolve_grade_msaa = compile_stage(args.uam, "frag", HERE / "scanout_resolve_grade_msaa_fsh.glsl", workdir)
        smaa_edge = compile_stage(args.uam, "frag", HERE / "scanout_smaa_edge_fsh.glsl", workdir)
        smaa_weight = compile_stage(args.uam, "frag", HERE / "scanout_smaa_weight_fsh.glsl", workdir)
        smaa_blend = compile_stage(args.uam, "frag", HERE / "scanout_smaa_blend_fsh.glsl", workdir)
        post_smaa = compile_stage(args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir)
        post_smaa_lean = compile_stage(args.uam, "frag", HERE / "scanout_post_smaa_lean_fsh.glsl", workdir)
        post_smaa_fast_gi1 = compile_stage(
            args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir,
            out_name="scanout_post_smaa_fast_gi1_fsh",
            defines={
                "POST_ENABLE_AO": 0,
                "POST_ENABLE_DEBUG": 0,
                "POST_ENABLE_LIGHTROOM": 0,
                "POST_ENABLE_FAR_CAS": 0,
                "POST_ENABLE_GAMMA": 0,
                "POST_GI_MODE": 1,
                "POST_COMPACT_CAS": 1,
            },
        )
        post_smaa_fast_gi1_vib = compile_stage(
            args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir,
            out_name="scanout_post_smaa_fast_gi1_vib_fsh",
            defines={
                "POST_ENABLE_AO": 0,
                "POST_ENABLE_DEBUG": 0,
                "POST_ENABLE_LIGHTROOM": 0,
                "POST_ENABLE_FAR_CAS": 0,
                "POST_ENABLE_GAMMA": 0,
                "POST_GI_MODE": 1,
                "POST_COMPACT_CAS": 1,
                "POST_GRADE_VIB_ONLY": 1,
            },
        )
        post_smaa_fast_gi2 = compile_stage(
            args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir,
            out_name="scanout_post_smaa_fast_gi2_fsh",
            defines={
                "POST_ENABLE_AO": 0,
                "POST_ENABLE_DEBUG": 0,
                "POST_ENABLE_LIGHTROOM": 0,
                "POST_ENABLE_FAR_CAS": 0,
                "POST_ENABLE_GAMMA": 0,
                "POST_GI_MODE": 2,
                "POST_COMPACT_CAS": 1,
            },
        )
        post_smaa_fast_nogi = compile_stage(
            args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir,
            out_name="scanout_post_smaa_fast_nogi_fsh",
            defines={
                "POST_ENABLE_AO": 0,
                "POST_ENABLE_DEBUG": 0,
                "POST_ENABLE_LIGHTROOM": 0,
                "POST_ENABLE_FAR_CAS": 0,
                "POST_ENABLE_GAMMA": 0,
                "POST_GI_MODE": 0,
                "POST_COMPACT_CAS": 1,
            },
        )
        post_smaa_no_ao = compile_stage(
            args.uam, "frag", HERE / "scanout_post_smaa_fsh.glsl", workdir,
            out_name="scanout_post_smaa_no_ao_fsh",
            defines={
                "POST_ENABLE_AO": 0,
                "POST_ENABLE_DEBUG": 0,
                "POST_ENABLE_LIGHTROOM": 1,
                "POST_ENABLE_FAR_CAS": 0,
                "POST_ENABLE_GAMMA": 1,
                "POST_GI_MODE": 3,
                "POST_COMPACT_CAS": 1,
            },
        )
        pica_normquat_align = compile_stage(
            args.uam, "geom", HERE / "pica_normquat_align_gsh.glsl", workdir
        )
    text = "\n".join([
        "#pragma once",
        "// Generated by tools/sm3dl/deko3d_scanout/gen.py (uam) from",
        "// tools/sm3dl/deko3d_scanout/scanout_{vsh,fsh,fxaa_fsh,round_fsh,post_fsh,ao_fsh,bloom_down_fsh,bloom_down_msaa_fsh,bloom_blur_fsh,xbrz_freescale_fsh,art_upscale_fsh,depth_resolve_fsh,color_resolve_fsh,direct_copy_msaa_fsh,ao_msaa_fsh,post_msaa_fsh,post_msaa_lean_fsh,resolve_grade_msaa_fsh,smaa_edge_fsh,smaa_weight_fsh,smaa_blend_fsh,post_smaa_fsh,post_smaa_lean_fsh}.glsl, depthonly_fsh.glsl, and pica_normquat_align_gsh.glsl. Do not edit by hand.",
        "#include <cstdint>",
        "",
        "#define SM3DL_HAS_FUSED_SMAA_POST_PERMUTATIONS 1",
        "#define SM3DL_HAS_FUSED_SMAA_POST_VIB_ONLY 1",
        "#define SM3DL_HAS_MSAA_POST_FAST_NOGI_VIB 1",
        "#define SM3DL_HAS_BLOOM_ADAPT_VS_HOIST 1",
        "#define SM3DL_HAS_DIRECT_COPY_MSAA 1",
        "",
        "namespace Fast::Deko3d {",
        array("kScanoutVertexDksh", vsh),
        array("kScanoutBloomDownVertexDksh", bloom_down_vsh),
        array("kScanoutBloomDownMsaaVertexDksh", bloom_down_msaa_vsh),
        array("kScanoutFragmentDksh", fsh),
        array("kScanoutFxaaFragmentDksh", fxaa),
        array("kDepthOnlyFragmentDksh", depth),
        array("kScanoutRoundFragmentDksh", round_fsh),
        array("kScanoutPostFragmentDksh", post),
        array("kScanoutAoFragmentDksh", ao),
        array("kScanoutBloomDownFragmentDksh", bloom_down),
        array("kScanoutBloomDownMsaaFragmentDksh", bloom_down_msaa),
        array("kScanoutBloomBlurFragmentDksh", bloom_blur),
        array("kScanoutXbrzFreescaleFragmentDksh", xbrz_freescale),
        array("kScanoutArtUpscaleFragmentDksh", art_upscale),
        array("kScanoutDepthResolveFragmentDksh", depth_resolve),
        array("kScanoutColorResolveFragmentDksh", color_resolve),
        array("kScanoutDirectCopyMsaaFragmentDksh", direct_copy_msaa),
        array("kScanoutAoMsaaFragmentDksh", ao_msaa),
        array("kScanoutPostMsaaFragmentDksh", post_msaa),
        array("kScanoutPostMsaaLeanFragmentDksh", post_msaa_lean),
        array("kScanoutPostMsaaFastNoGiVibFragmentDksh", post_msaa_fast_nogi_vib),
        array("kScanoutResolveGradeMsaaFragmentDksh", resolve_grade_msaa),
        array("kScanoutSmaaEdgeFragmentDksh", smaa_edge),
        array("kScanoutSmaaWeightFragmentDksh", smaa_weight),
        array("kScanoutSmaaBlendFragmentDksh", smaa_blend),
        array("kScanoutPostSmaaFragmentDksh", post_smaa),
        array("kScanoutPostSmaaLeanFragmentDksh", post_smaa_lean),
        array("kScanoutPostSmaaFastGi1FragmentDksh", post_smaa_fast_gi1),
        array("kScanoutPostSmaaFastGi1VibFragmentDksh", post_smaa_fast_gi1_vib),
        array("kScanoutPostSmaaFastGi2FragmentDksh", post_smaa_fast_gi2),
        array("kScanoutPostSmaaFastNoGiFragmentDksh", post_smaa_fast_nogi),
        array("kScanoutPostSmaaNoAoFragmentDksh", post_smaa_no_ao),
        array("kPicaNormquatAlignGeometryDksh", pica_normquat_align),
        "} // namespace Fast::Deko3d",
        "",
    ])
    out_path.write_text(text)
    print(f"{out_path}: vertex {len(vsh)} B, fragment {len(fsh)} B, fxaa {len(fxaa)} B, "
          f"depth-only {len(depth)} B, round {len(round_fsh)} B, post {len(post)} B, "
          f"ao {len(ao)} B, bloom down vsh {len(bloom_down_vsh)} B, bloom down msaa vsh {len(bloom_down_msaa_vsh)} B, "
          f"bloom down {len(bloom_down)} B, bloom down msaa {len(bloom_down_msaa)} B, "
          f"bloom blur {len(bloom_blur)} B, "
          f"xbrz freescale {len(xbrz_freescale)} B, art upscale {len(art_upscale)} B, depth resolve {len(depth_resolve)} B, "
          f"color resolve {len(color_resolve)} B, direct copy msaa {len(direct_copy_msaa)} B, ao msaa {len(ao_msaa)} B, "
          f"post msaa {len(post_msaa)} B, post msaa lean {len(post_msaa_lean)} B, "
          f"post msaa fast_nogi_vib {len(post_msaa_fast_nogi_vib)} B, resolve grade msaa {len(resolve_grade_msaa)} B, smaa edge {len(smaa_edge)} B, "
          f"smaa weight {len(smaa_weight)} B, smaa blend {len(smaa_blend)} B, post smaa {len(post_smaa)} B, post smaa lean {len(post_smaa_lean)} B, "
          f"post smaa fast_gi1 {len(post_smaa_fast_gi1)} B, post smaa fast_gi1_vib {len(post_smaa_fast_gi1_vib)} B, post smaa fast_gi2 {len(post_smaa_fast_gi2)} B, "
          f"post smaa fast_nogi {len(post_smaa_fast_nogi)} B, post smaa no_ao {len(post_smaa_no_ao)} B, "
          f"pica normquat align geom {len(pica_normquat_align)} B")


if __name__ == "__main__":
    main()
