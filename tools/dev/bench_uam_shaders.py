#!/usr/bin/env python3
"""Offline Maxwell GM20B (Tegra X1) shader cost benchmark using devkitPro uam.

Compiles Starboard's Deko3D scanout/post shaders plus representative generated
PICA fragment shaders through host or container uam, parses the emitted DKSH
header, raw Maxwell bytecode size, and TGSI IR, and reports:
  Code Bytes, GPRs, SM Occupancy %, Scratch Bytes, Early-Z,
  TGSI ops, Texture ops, Branches.

Supports --json <out> and --compare <baseline.json> (exits non-zero if GPRs
cross Maxwell 32/64 occupancy cliffs, per-warp scratch > 0, code bytes regress
more than 10%, or hardware Early-Z is lost).
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Sequence


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SCANOUT_DIR = REPO_ROOT / "tools" / "sm3dl" / "deko3d_scanout"

DKSH_MAGIC = 0x48534B44  # "DKSH"
DKSH_PROGRAM_TYPE_NAMES = {
    0: "vert",
    1: "frag",
    2: "geom",
    3: "tess_ctrl",
    4: "tess_eval",
    5: "comp",
}

DEFAULT_SCANOUT_SHADERS: tuple[tuple[str, str, str], ...] = (
    ("scanout_post_fsh", "frag", "scanout_post_fsh.glsl"),
    ("scanout_ao_fsh", "frag", "scanout_ao_fsh.glsl"),
    ("scanout_bloom_down_fsh", "frag", "scanout_bloom_down_fsh.glsl"),
    ("scanout_bloom_blur_fsh", "frag", "scanout_bloom_blur_fsh.glsl"),
    ("scanout_fxaa_fsh", "frag", "scanout_fxaa_fsh.glsl"),
)

EXTRA_SCANOUT_SHADERS: tuple[tuple[str, str, str], ...] = (
    ("scanout_vsh", "vert", "scanout_vsh.glsl"),
    ("scanout_fsh", "frag", "scanout_fsh.glsl"),
    ("scanout_round_fsh", "frag", "scanout_round_fsh.glsl"),
    ("depthonly_fsh", "frag", "depthonly_fsh.glsl"),
)

# Representative GLSL 4.30 PICA fragment shader archetypes matching Starboard's
# v8 fast-math Early-Z opaque lit path, alpha-cutout TEV path, and multi-light path.
REPRESENTATIVE_PICA_SHADERS: tuple[tuple[str, str, str], ...] = (
    (
        "pica_opaque_lit_fast",
        "frag",
        """#version 430 core
layout(early_fragment_tests) in;
layout(location = 0) in vec4 primary_color;
layout(location = 1) in vec2 texcoord0;
layout(location = 2) in vec4 normquat;
layout(location = 3) in vec3 view_pos;
layout(location = 0) out vec4 frag_color;

layout(binding = 0) uniform sampler2D tex0;
layout(binding = 1) uniform sampler1DArray lut_tex;
layout(std140, binding = 0) uniform PicaUniforms {
    vec4 light_dir;
    vec4 light_diffuse;
    vec4 light_specular;
    vec4 global_ambient;
    vec4 tev_const0;
    vec4 fog_color;
    vec4 fog_params;
};

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    vec4 tex0_c = texture(tex0, texcoord0);
    vec4 q = normquat * inversesqrt(max(dot(normquat, normquat), 1.0e-8));
    vec3 n = quat_rotate(q, vec3(0.0, 0.0, 1.0));
    vec3 v = view_pos * inversesqrt(max(dot(view_pos, view_pos), 1.0e-8));
    vec3 l = light_dir.xyz;
    vec3 h = normalize(l + v);
    float ndl = max(dot(n, l), 0.0);
    float ndh = max(dot(n, h), 0.0);
    float d0 = texture(lut_tex, vec2(ndh, 0.0)).r;
    vec3 lit = global_ambient.rgb + light_diffuse.rgb * ndl + light_specular.rgb * d0;
    vec3 tev0 = tex0_c.rgb * primary_color.rgb;
    vec3 tev1 = clamp(tev0 * lit + tev_const0.rgb, 0.0, 1.0);
    float fog_f = clamp(gl_FragCoord.z * fog_params.x + fog_params.y, 0.0, 1.0);
    vec3 out_rgb = mix(fog_color.rgb, tev1, fog_f);
    frag_color = vec4(out_rgb, tex0_c.a * primary_color.a);
}
""",
    ),
    (
        "pica_alphacut_tev_fast",
        "frag",
        """#version 430 core
layout(location = 0) in vec4 primary_color;
layout(location = 1) in vec2 texcoord0;
layout(location = 2) in vec2 texcoord1;
layout(location = 0) out vec4 frag_color;

layout(binding = 0) uniform sampler2D tex0;
layout(binding = 1) uniform sampler2D tex1;
layout(std140, binding = 0) uniform PicaTevUniforms {
    vec4 const0;
    vec4 const1;
    vec4 alpha_params;
};

void main() {
    vec4 t0 = texture(tex0, texcoord0);
    vec4 t1 = texture(tex1, texcoord1);
    vec4 comb0 = clamp(t0 * primary_color + const0, 0.0, 1.0);
    vec4 comb1 = clamp(mix(comb0, t1, const1.a), 0.0, 1.0);
    if (comb1.a <= alpha_params.x) {
        discard;
    }
    frag_color = comb1;
}
""",
    ),
    (
        "pica_multilight_fog_fast",
        "frag",
        """#version 430 core
layout(early_fragment_tests) in;
layout(location = 0) in vec4 primary_color;
layout(location = 1) in vec2 texcoord0;
layout(location = 2) in vec2 texcoord1;
layout(location = 3) in vec4 normquat;
layout(location = 4) in vec3 view_pos;
layout(location = 0) out vec4 frag_color;

layout(binding = 0) uniform sampler2D tex0;
layout(binding = 1) uniform sampler2D tex1;
layout(binding = 2) uniform sampler1DArray lut_tex;
layout(std140, binding = 0) uniform PicaMultiLight {
    vec4 lpos[3];
    vec4 ldiff[3];
    vec4 lspec[3];
    vec4 lamb;
    vec4 tev_const[3];
    vec4 fog_color;
};

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    vec4 t0 = texture(tex0, texcoord0);
    vec4 t1 = texture(tex1, texcoord1);
    vec4 q = normquat * inversesqrt(max(dot(normquat, normquat), 1.0e-8));
    vec3 n = quat_rotate(q, vec3(0.0, 0.0, 1.0));
    vec3 v = view_pos * inversesqrt(max(dot(view_pos, view_pos), 1.0e-8));
    vec3 diff_sum = lamb.rgb;
    vec3 spec_sum = vec3(0.0);
    for (int i = 0; i < 3; ++i) {
        vec3 lv = lpos[i].xyz - view_pos * lpos[i].w;
        float inv_d = inversesqrt(max(dot(lv, lv), 1.0e-8));
        vec3 l = lv * inv_d;
        vec3 h = normalize(l + v);
        float ndl = max(dot(n, l), 0.0);
        float ndh = max(dot(n, h), 0.0);
        float lut = texture(lut_tex, vec2(ndh, float(i))).r;
        diff_sum += ldiff[i].rgb * ndl;
        spec_sum += lspec[i].rgb * lut;
    }
    vec4 s0 = clamp(t0 * primary_color, 0.0, 1.0);
    vec4 s1 = clamp(mix(s0, t1, tev_const[0].a) * vec4(diff_sum, 1.0), 0.0, 1.0);
    vec3 s2 = clamp(s1.rgb + spec_sum * tev_const[1].rgb, 0.0, 1.0);
    vec3 final_rgb = mix(fog_color.rgb, s2, clamp(tev_const[2].x, 0.0, 1.0));
    frag_color = vec4(final_rgb, s1.a);
}
""",
    ),
)

TGSI_OP_RE = re.compile(r"^\s*\d+:\s+([A-Z0-9_]+)\b")
TGSI_TEX_OPS = frozenset({
    "TEX", "TEX_LZ", "TXB", "TXB2", "TXD", "TXF", "TXF_LZ", "TXL", "TXL2",
    "TXP", "TXQ", "TG4", "LODQ", "SAMPLE", "SAMPLE_B", "SAMPLE_C",
    "SAMPLE_C_LZ", "SAMPLE_D", "SAMPLE_I", "SAMPLE_L", "TEX2",
})
TGSI_BRANCH_OPS = frozenset({
    "IF", "UIF", "BGNLOOP", "BRK", "CONT", "CAL", "SWITCH", "KILL", "KILL_IF",
})

# Batch compiler snippet executed inside the Podman builder container in one roundtrip.
_CONTAINER_BATCH_PY = r"""
import base64, json, pathlib, subprocess, sys, tempfile

payload = json.loads(sys.stdin.read())
uam = payload["uam"]
results = []
with tempfile.TemporaryDirectory(prefix="starboard_uam_") as td:
    td_path = pathlib.Path(td)
    for idx, item in enumerate(payload["shaders"]):
        name = item["name"]
        stage = item["stage"]
        src_path = td_path / f"s{idx}_{name}.glsl"
        dksh_path = td_path / f"s{idx}_{name}.dksh"
        raw_path = td_path / f"s{idx}_{name}.raw"
        tgsi_path = td_path / f"s{idx}_{name}.tgsi"
        src_path.write_text(item["glsl"], encoding="utf-8")
        proc = subprocess.run(
            [uam, "-s", stage, "-o", str(dksh_path), "-r", str(raw_path), "-t", str(tgsi_path), str(src_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not dksh_path.is_file():
            results.append({
                "name": name,
                "stage": stage,
                "ok": False,
                "error": (proc.stderr or proc.stdout or f"uam exit {proc.returncode}").strip(),
            })
        else:
            results.append({
                "name": name,
                "stage": stage,
                "ok": True,
                "dksh_b64": base64.b64encode(dksh_path.read_bytes()).decode("ascii"),
                "raw_code_bytes": raw_path.stat().st_size if raw_path.is_file() else None,
                "tgsi": tgsi_path.read_text(encoding="utf-8", errors="replace") if tgsi_path.is_file() else "",
            })
print(json.dumps({"results": results}))
"""


def maxwell_sm_occupancy_pct(num_gprs: int) -> float:
    """Compute theoretical Maxwell GM20B (Tegra X1, SM_53) register-limited SM occupancy %.

    Maxwell SM has 65,536 32-bit registers split across 4 warp-scheduler partitions
    (16,384 regs/partition, max 16 warps/partition = 64 warps/SM). Registers are
    allocated in 256-register blocks per warp (8 GPRs per thread granularity).
    """
    if num_gprs <= 0:
        return 100.0
    alloc_gprs = max(8, ((num_gprs + 7) // 8) * 8)
    regs_per_warp = alloc_gprs * 32
    warps_per_partition = min(16, 16384 // regs_per_warp)
    active_warps = warps_per_partition * 4
    return round(100.0 * active_warps / 64.0, 2)


def parse_dksh_metrics(dksh_bytes: bytes, *, raw_code_bytes: int | None = None) -> dict[str, Any]:
    """Parse DkshHeader + first DkshProgramHeader from a uam .dksh binary."""
    if len(dksh_bytes) < 24:
        raise ValueError(f"DKSH too short ({len(dksh_bytes)} bytes)")
    magic, header_sz, control_sz, code_sz, programs_off, num_programs = struct.unpack_from(
        "<6I", dksh_bytes, 0
    )
    if magic != DKSH_MAGIC:
        raise ValueError(f"invalid DKSH magic: 0x{magic:08x}")
    if num_programs < 1 or programs_off + 64 > len(dksh_bytes) or programs_off + 64 > control_sz:
        raise ValueError(
            f"invalid DKSH layout: programs={num_programs} programs_off={programs_off} control_sz={control_sz}"
        )
    if control_sz + code_sz > len(dksh_bytes):
        raise ValueError(
            f"DKSH truncated: control_sz({control_sz}) + code_sz({code_sz}) > {len(dksh_bytes)}"
        )

    prog_type, entrypoint, num_gprs, constbuf1_off, constbuf1_sz, per_warp_scratch = struct.unpack_from(
        "<6I", dksh_bytes, programs_off
    )
    stage_name = DKSH_PROGRAM_TYPE_NAMES.get(prog_type, f"type_{prog_type}")

    early_z: bool | None = None
    if prog_type == 1:  # DkshProgramType_Fragment
        _, early_flag, _, _ = struct.unpack_from("<4B", dksh_bytes, programs_off + 24)
        early_z = bool(early_flag)

    if raw_code_bytes is not None:
        code_bytes = int(raw_code_bytes)
    else:
        hdr_pad = 0x80 if prog_type != 5 else 0
        if constbuf1_off > hdr_pad:
            code_bytes = int(constbuf1_off - hdr_pad)
        else:
            code_bytes = max(0, int(code_sz - hdr_pad))

    return {
        "stage": stage_name,
        "code_bytes": code_bytes,
        "dksh_code_section_bytes": int(code_sz),
        "dksh_total_bytes": len(dksh_bytes),
        "constbuf1_bytes": int(constbuf1_sz),
        "gprs": int(num_gprs),
        "sm_occupancy_pct": maxwell_sm_occupancy_pct(int(num_gprs)),
        "scratch_bytes": int(per_warp_scratch),
        "early_z": early_z,
        "entrypoint": int(entrypoint),
    }


def parse_tgsi_metrics(tgsi_text: str) -> dict[str, int]:
    """Count total TGSI instructions, texture sampling ops, and control-flow branches."""
    tgsi_ops = 0
    tex_ops = 0
    branches = 0
    discards = 0
    for line in tgsi_text.splitlines():
        m = TGSI_OP_RE.match(line)
        if not m:
            continue
        op = m.group(1)
        if op == "END":
            continue
        tgsi_ops += 1
        if op in TGSI_TEX_OPS:
            tex_ops += 1
        if op in TGSI_BRANCH_OPS:
            branches += 1
        if op in ("KILL", "KILL_IF"):
            discards += 1
    return {
        "tgsi_ops": tgsi_ops,
        "tex_ops": tex_ops,
        "branches": branches,
        "discards": discards,
    }


def collect_default_shaders(
    *,
    scanout_dir: pathlib.Path = SCANOUT_DIR,
    include_all_scanout: bool = False,
    include_pica: bool = True,
    extra_glsl: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build the ordered list of {name, stage, glsl, source} shader entries to benchmark."""
    items: list[dict[str, str]] = []
    scanout_specs = list(DEFAULT_SCANOUT_SHADERS)
    if include_all_scanout:
        scanout_specs.extend(EXTRA_SCANOUT_SHADERS)

    for name, stage, fname in scanout_specs:
        path = scanout_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing scanout shader: {path}")
        items.append({
            "name": name,
            "stage": stage,
            "glsl": path.read_text(encoding="utf-8"),
            "source": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        })

    if include_pica:
        for name, stage, src in REPRESENTATIVE_PICA_SHADERS:
            items.append({
                "name": name,
                "stage": stage,
                "glsl": src,
                "source": "builtin:pica_template",
            })

    for spec in extra_glsl:
        if ":" in spec and not pathlib.Path(spec).is_file():
            raw_path, stage = spec.rsplit(":", 1)
        else:
            raw_path = spec
            low = pathlib.Path(raw_path).stem.lower()
            stage = "vert" if ("vsh" in low or low.endswith("_vs")) else "frag"
        path = pathlib.Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"missing GLSL file: {path}")
        items.append({
            "name": path.stem,
            "stage": stage,
            "glsl": path.read_text(encoding="utf-8"),
            "source": str(path),
        })

    return items


def _compile_shaders_host(shaders: Sequence[dict[str, str]], uam_path: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="starboard_uam_host_") as td:
        td_path = pathlib.Path(td)
        for idx, item in enumerate(shaders):
            name = item["name"]
            stage = item["stage"]
            src_path = td_path / f"s{idx}_{name}.glsl"
            dksh_path = td_path / f"s{idx}_{name}.dksh"
            raw_path = td_path / f"s{idx}_{name}.raw"
            tgsi_path = td_path / f"s{idx}_{name}.tgsi"
            src_path.write_text(item["glsl"], encoding="utf-8")
            proc = subprocess.run(
                [uam_path, "-s", stage, "-o", str(dksh_path), "-r", str(raw_path), "-t", str(tgsi_path), str(src_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not dksh_path.is_file():
                results.append({
                    "name": name,
                    "stage": stage,
                    "source": item.get("source", ""),
                    "ok": False,
                    "error": (proc.stderr or proc.stdout or f"uam exit {proc.returncode}").strip(),
                })
                continue
            dksh_m = parse_dksh_metrics(
                dksh_path.read_bytes(),
                raw_code_bytes=raw_path.stat().st_size if raw_path.is_file() else None,
            )
            tgsi_m = parse_tgsi_metrics(
                tgsi_path.read_text(encoding="utf-8", errors="replace") if tgsi_path.is_file() else ""
            )
            results.append({
                "name": name,
                "source": item.get("source", ""),
                "ok": True,
                **dksh_m,
                **tgsi_m,
            })
    return results


def _compile_shaders_container(
    shaders: Sequence[dict[str, str]],
    container: str,
    container_uam: str = "/opt/devkitpro/tools/bin/uam",
) -> list[dict[str, Any]]:
    payload = json.dumps({
        "uam": container_uam,
        "shaders": [{"name": s["name"], "stage": s["stage"], "glsl": s["glsl"]} for s in shaders],
    })
    proc = subprocess.run(
        ["podman", "exec", "-i", container, "python3", "-c", _CONTAINER_BATCH_PY],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"podman exec uam batch failed in '{container}' (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    data = json.loads(proc.stdout)
    source_by_name = {s["name"]: s.get("source", "") for s in shaders}
    out: list[dict[str, Any]] = []
    for item in data.get("results") or []:
        name = item["name"]
        if not item.get("ok"):
            out.append({
                "name": name,
                "stage": item.get("stage", "?"),
                "source": source_by_name.get(name, ""),
                "ok": False,
                "error": item.get("error", "unknown uam failure"),
            })
            continue
        dksh_bytes = base64.b64decode(item["dksh_b64"])
        dksh_m = parse_dksh_metrics(dksh_bytes, raw_code_bytes=item.get("raw_code_bytes"))
        tgsi_m = parse_tgsi_metrics(item.get("tgsi", ""))
        out.append({
            "name": name,
            "source": source_by_name.get(name, ""),
            "ok": True,
            **dksh_m,
            **tgsi_m,
        })
    return out


def compile_and_benchmark_shaders(
    shaders: Sequence[dict[str, str]],
    *,
    uam_path: str | None = None,
    container: str = "starboard-dev-builder",
) -> tuple[str, list[dict[str, Any]]]:
    """Compile shaders via local uam if available, else via Podman builder container."""
    if uam_path:
        return (f"host:{uam_path}", _compile_shaders_host(shaders, uam_path))
    host_uam = shutil.which("uam")
    if not host_uam and pathlib.Path("/opt/devkitpro/tools/bin/uam").is_file():
        host_uam = "/opt/devkitpro/tools/bin/uam"
    if host_uam:
        return (f"host:{host_uam}", _compile_shaders_host(shaders, host_uam))
    return (f"podman:{container}", _compile_shaders_container(shaders, container))


def compare_benchmarks(
    current_shaders: Sequence[dict[str, Any]],
    baseline_shaders: Sequence[dict[str, Any]],
    *,
    max_code_regress_pct: float = 10.0,
    allow_scratch: bool = False,
) -> dict[str, Any]:
    """Compare current shader metrics against a baseline and flag Maxwell regressions.

    Regressions:
      - Compilation failure (ok == False).
      - Per-warp scratch > 0 (unless allow_scratch=True).
      - GPRs crossing Maxwell 32-GPR or 64-GPR occupancy cliffs upward.
      - Code bytes regressing by > max_code_regress_pct (default 10%).
      - Hardware Early-Z lost (True -> False).
    """
    base_by_name = {s["name"]: s for s in baseline_shaders}
    regressions: list[str] = []
    deltas: dict[str, dict[str, Any]] = {}

    for cur in current_shaders:
        name = cur["name"]
        if not cur.get("ok"):
            regressions.append(f"{name}: compilation failed ({cur.get('error', 'unknown')})")
            continue

        scratch = int(cur.get("scratch_bytes", 0))
        if not allow_scratch and scratch > 0:
            regressions.append(f"{name}: per-warp scratch={scratch}B (expected 0B)")

        base = base_by_name.get(name)
        if base is None or not base.get("ok"):
            continue

        cur_gprs = int(cur.get("gprs", 0))
        base_gprs = int(base.get("gprs", 0))
        cur_occ = float(cur.get("sm_occupancy_pct", 0.0))
        base_occ = float(base.get("sm_occupancy_pct", 0.0))
        cur_code = int(cur.get("code_bytes", 0))
        base_code = int(base.get("code_bytes", 0))
        code_delta = cur_code - base_code
        code_pct = round(100.0 * code_delta / base_code, 2) if base_code > 0 else 0.0

        deltas[name] = {
            "code_delta": code_delta,
            "code_pct": code_pct,
            "gpr_delta": cur_gprs - base_gprs,
            "occ_delta": round(cur_occ - base_occ, 2),
            "scratch_delta": scratch - int(base.get("scratch_bytes", 0)),
        }

        for cliff in (32, 64):
            if base_gprs <= cliff < cur_gprs:
                regressions.append(
                    f"{name}: crossed Maxwell {cliff}-GPR occupancy cliff "
                    f"({base_gprs} -> {cur_gprs} GPRs, SM occ {base_occ:.2f}% -> {cur_occ:.2f}%)"
                )

        if base_code > 0 and code_pct > max_code_regress_pct:
            regressions.append(
                f"{name}: code bytes regressed +{code_pct:.2f}% "
                f"({base_code} -> {cur_code} B, limit +{max_code_regress_pct:.1f}%)"
            )

        if base.get("early_z") is True and cur.get("early_z") is False:
            regressions.append(f"{name}: lost hardware Early-Z (early_fragment_tests True -> False)")

    return {
        "passed": len(regressions) == 0,
        "regressions": regressions,
        "deltas": deltas,
    }


def format_table(
    shaders: Sequence[dict[str, Any]],
    *,
    backend: str = "",
    comparison: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    header = "=== Starboard Maxwell (GM20B) uam Shader Benchmark"
    if backend:
        header += f" [{backend}]"
    header += " ==="
    lines.append(header)

    deltas = (comparison or {}).get("deltas") or {}
    if comparison is not None:
        lines.append(
            f"{'Shader':26s} {'Stg':4s} {'Code B':>8s} {'Delta':>8s} {'GPRs':>5s} "
            f"{'SM Occ':>7s} {'Scratch':>8s} {'EarlyZ':>6s} {'TGSI':>5s} {'Tex':>4s} {'Br':>4s}"
        )
        lines.append("-" * 101)
    else:
        lines.append(
            f"{'Shader':26s} {'Stg':4s} {'Code B':>8s} {'GPRs':>5s} "
            f"{'SM Occ':>7s} {'Scratch':>8s} {'EarlyZ':>6s} {'TGSI':>5s} {'Tex':>4s} {'Br':>4s}"
        )
        lines.append("-" * 92)

    for s in shaders:
        name = s["name"][:26]
        if not s.get("ok"):
            lines.append(f"{name:26s} FAIL  {s.get('error', '')}")
            continue
        ez = "ON" if s.get("early_z") is True else ("OFF" if s.get("early_z") is False else "-")
        if comparison is not None:
            d = deltas.get(s["name"])
            delta_s = f"{d['code_pct']:+6.1f}%" if d is not None else "    new"
            lines.append(
                f"{name:26s} {s['stage']:4s} {s['code_bytes']:8d} {delta_s:>8s} {s['gprs']:5d} "
                f"{s['sm_occupancy_pct']:6.1f}% {s['scratch_bytes']:7d}B {ez:>6s} "
                f"{s['tgsi_ops']:5d} {s['tex_ops']:4d} {s['branches']:4d}"
            )
        else:
            lines.append(
                f"{name:26s} {s['stage']:4s} {s['code_bytes']:8d} {s['gprs']:5d} "
                f"{s['sm_occupancy_pct']:6.1f}% {s['scratch_bytes']:7d}B {ez:>6s} "
                f"{s['tgsi_ops']:5d} {s['tex_ops']:4d} {s['branches']:4d}"
            )

    if comparison is not None:
        status = "PASS" if comparison["passed"] else "FAIL"
        lines.append(f"-> Baseline compare: {status}")
        for msg in comparison["regressions"]:
            lines.append(f"   REGRESSION: {msg}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Offline Maxwell GM20B shader cost benchmark via devkitPro uam."
    )
    ap.add_argument("--uam", default=None, help="Path to local host uam binary (auto-falls back to Podman)")
    ap.add_argument("--container", default="starboard-dev-builder", help="Podman builder container name")
    ap.add_argument("--all-scanout", action="store_true", help="Include all scanout/vertex/depth-only shaders")
    ap.add_argument("--no-pica", action="store_true", help="Skip representative PICA fragment shader templates")
    ap.add_argument("--glsl", action="append", default=[], help="Extra GLSL file path (optional :vert|:frag suffix)")
    ap.add_argument("--json", dest="json_out", default=None, help="Write JSON report to path (or '-' for stdout)")
    ap.add_argument("--compare", type=pathlib.Path, default=None, help="Compare against baseline JSON and gate regressions")
    ap.add_argument("--max-code-regress-pct", type=float, default=10.0, help="Max allowed code-byte regression pct (default: 10.0)")
    ap.add_argument("--allow-scratch", action="store_true", help="Do not fail compare gate on scratch_bytes > 0")
    args = ap.parse_args(argv)

    try:
        shaders = collect_default_shaders(
            include_all_scanout=args.all_scanout,
            include_pica=not args.no_pica,
            extra_glsl=args.glsl,
        )
        backend, results = compile_and_benchmark_shaders(
            shaders,
            uam_path=args.uam,
            container=args.container,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    comparison: dict[str, Any] | None = None
    if args.compare is not None:
        if not args.compare.is_file():
            print(f"error: baseline JSON not found: {args.compare}", file=sys.stderr)
            return 2
        baseline_doc = json.loads(args.compare.read_text(encoding="utf-8"))
        baseline_shaders = baseline_doc.get("shaders") if isinstance(baseline_doc, dict) else baseline_doc
        comparison = compare_benchmarks(
            results,
            baseline_shaders or [],
            max_code_regress_pct=args.max_code_regress_pct,
            allow_scratch=args.allow_scratch,
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "backend": backend,
        "shaders": results,
    }
    if comparison is not None:
        payload["comparison"] = comparison

    if args.json_out == "-":
        print(json.dumps(payload, indent=2))
    else:
        print(format_table(results, backend=backend, comparison=comparison))
        if args.json_out:
            out_path = pathlib.Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if any(not r.get("ok") for r in results):
        return 1
    if comparison is not None and not comparison["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
