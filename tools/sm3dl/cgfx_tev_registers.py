# Converts the CGFX materials (CMDL -> MTOB) of all .szs (Yaz0 + NARC) of a
# Super Mario 3D Land romfs into PICA registers, in the same format as
# cmb_tev_registers.py: "<id> <reg>=<value> ...", one per unique material, plus the
# sidecar <output>.luz with the ids that turn on fragment lighting. So
# deko3d_register_glsl_dump and deko3d_shader_predict.py work unchanged.
#
#   python3 -I tools/sm3dl/cgfx_tev_registers.py <romfs-folder> <output.txt> [--census]
#
# Spike 05/11 (SM3DL): 1079 CGFX, 1066 models, 4579 materials (4146 with fragment
# lighting), 332 unique TEV programs, 395 unique materials (289 lit) -> 333 GLSL.
#
# Difference from the CMB: the CGFX already stores the fragment shader as ready
# PICA commands (value + command header), so there is no GL -> PICA table; the script
# only copies the values and checks the headers. Layout (little-endian, pointers
# relative to the field itself; validated on the 1078 SM3DL .bcmdl on 05/11, see
# validate() and the anomaly counter printed at the end):
#
#   CGFX  0x00 "CGFX" fffe | u16 header size (0x14) | u32 revision | u32 size | u32 section count
#         DATA at <header size>: "DATA" u32 size | 16 × (u32 count, s32 ptr to DICT); [0] = models
#   DICT  "DICT" u32 size | u32 n | root + n nodes of 0x10 (u32 bit, u16 left, u16 right,
#         s32 name ptr @+8, s32 data ptr @+0xC)
#   CMDL  +0x00 u32 type (0x40000012 / 0x40000092) | +0x04 "CMDL" | +0x0C name ptr
#         +0xBC u32 material count | +0xC0 ptr to the MTOB DICT
#   MTOB  +0x00 u32 0x08000000 | +0x04 "MTOB" | +0x0C name ptr
#         +0x18 u32 flags (bit0 = fragment lighting, bit4 = fog)
#         +0x1C u32 TexCoordConfig (0..5 = 0120, 0110, 0111, 0112, 0121, 0122:
#               coordinate used by tex0/tex1/tex2/proctex)
#         +0x274/+0x278/+0x27C ptr TextureMapper 0..2 (0 = unit off)
#         +0x280 ptr procedural mapper | +0x284 ptr SHDR | +0x288 ptr FragmentShader
#   FragmentShader (FS)
#         +0x00 float4 TEV buffer color | +0x10 u32 fragment lighting flags
#         +0x14 layer config | +0x18 fresnel | +0x1C bump tex | +0x20 bump mode
#         +0x24 bump renormalize | +0x28 ptr LUT tables
#         +0x2C 6 stages × 0x1C: u32 constant color index, source, header
#               (0x804F00C0 + stage base: write of 5 consecutive registers),
#               operand, combine, const color, scale  (raw PICA values)
#         +0xD4 value/+0xD8 header 0x000F0104 (alpha test)
#         +0xDC value/+0xE0 header 0x000F00FD (TEV buffer color)
#         +0xE4 value/+0xE8 header 0x000200E0 (byte 1 only: buffer update bits)
#         +0xEC value/+0xF0 header 0x000201C3 (byte 1 of the light config1)
#
# Emitted registers (same as the CMB ones): 0xC0.. +0/+1/+2/+4 of the 6 stages,
# 0xE0 (bits 8..15), 0x80 (units 0..2 with a mapper; bit 13 when tex2 uses
# coordinate 1; bit 10 + bits 8..9 for procedural texture) and 0x104 only when
# alpha test is on. The constant color (+3) is left out as in the CMB.
from __future__ import annotations

import collections
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctr_narc  # noqa: E402

STAGE_BASE = (0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8)
CMDL_MATERIALS = 0xBC
MTOB_FLAGS, MTOB_TEXCOORD, MTOB_MAPPERS, MTOB_PROCTEX, MTOB_FRAGSHADER = 0x18, 0x1C, 0x274, 0x280, 0x288
FS_STAGES, FS_STAGE_SIZE, FS_TAIL = 0x2C, 0x1C, 0xD4
# TexCoordConfig -> (tex2 uses coordinate 1, coordinate of the procedural texture)
TEXCOORD_CONFIG = {0: (False, 0), 1: (True, 0), 2: (True, 1), 3: (True, 2), 4: (False, 1), 5: (False, 2)}
VALID_SOURCES = {0, 1, 2, 3, 4, 5, 6, 0xD, 0xE, 0xF}
VALID_COLOR_OPERANDS = {0, 1, 2, 3, 4, 5, 8, 9, 0xC, 0xD}
# CGFX FragmentLightingTable slots (ReflectR, ReflectG, ReflectB, D0, D1, Fresnel)
# -> (PICA LUT sampler index 0..6, Config1 disable bit)
CGFX_LUT_SLOTS = ((6, 20), (5, 21), (4, 22), (0, 16), (1, 17), (3, 19))


class CgfxError(ValueError):
    pass


def _u32(d: bytes, at: int) -> int:
    return struct.unpack_from('<I', d, at)[0]


def _ptr(d: bytes, at: int) -> int:
    rel = struct.unpack_from('<i', d, at)[0]
    return at + rel if rel else 0


def _name(d: bytes, at: int) -> str:
    p = _ptr(d, at)
    if not p:
        return ''
    return d[p:d.index(b'\0', p)].decode('latin1')


def dict_entries(d: bytes, at: int) -> list[tuple[str, int]]:
    if d[at:at + 4] != b'DICT':
        raise CgfxError(f'DICT expected at 0x{at:x}')
    n = _u32(d, at + 8)
    if n > 0x10000:
        raise CgfxError(f'DICT with {n} entries')
    out = []
    for i in range(1, n + 1):
        node = at + 0xC + i * 0x10
        out.append((_name(d, node + 8), _ptr(d, node + 0xC)))
    return out


def luts_abs_map(d: bytes) -> dict[tuple[str, str], bool]:
    """Reads DATA[2] (LUTS) and returns (table_name, lut_name) -> isAbs."""
    if d[:4] != b'CGFX':
        return {}
    data = struct.unpack_from('<H', d, 6)[0]
    if d[data:data + 4] != b'DATA' or not _u32(d, data + 24):
        return {}
    out: dict[tuple[str, str], bool] = {}
    for tname, tobj in dict_entries(d, _ptr(d, data + 28)):
        sub = _ptr(d, tobj + 0x1C)
        if sub and d[sub:sub + 4] == b'DICT':
            for cname, cobj in dict_entries(d, sub):
                out[(tname, cname)] = bool(_u32(d, cobj + 8) & 1)
    return out


def iter_szs_archives(root: str):
    """Iterates (name, bytes_szs) of an extracted folder or IVFC image romfs.bin."""
    if os.path.isfile(root):
        with open(root, 'rb') as img:
            head = img.read(0x60)
            if head[:4] != b'IVFC':
                raise ValueError(f'{root}: not an IVFC RomFS image')
            mhs = struct.unpack_from('<I', head, 0x08)[0]
            bb = struct.unpack_from('<I', head, 0x4C)[0]
            l3 = (0x60 + mhs + (1 << bb) - 1) & ~((1 << bb) - 1)
            img.seek(l3)
            _, _, _, dmo, dml, _, _, fmo, fml, fdo = struct.unpack('<10I', img.read(40))
            img.seek(l3 + dmo)
            dirmeta = img.read(dml)
            img.seek(l3 + fmo)
            filemeta = img.read(fml)
            entries: list[tuple[str, int, int]] = []

            def walk(doff: int, path: str) -> None:
                _, _, child, ffile, _, nlen = struct.unpack_from('<6I', dirmeta, doff)
                dname = dirmeta[doff + 24:doff + 24 + nlen].decode('utf-16le')
                here = path + dname + ('/' if doff else '')
                f = ffile
                while f != 0xFFFFFFFF:
                    _, fsib, dofs, size, _, fnl = struct.unpack_from('<IIQQII', filemeta, f)
                    fname = filemeta[f + 32:f + 32 + fnl].decode('utf-16le')
                    if fname.endswith('.szs'):
                        entries.append((here + fname, dofs, size))
                    f = fsib
                c = child
                while c != 0xFFFFFFFF:
                    walk(c, here)
                    c = struct.unpack_from('<I', dirmeta, c + 4)[0]

            walk(0, '')
            for name, dofs, size in sorted(entries):
                img.seek(l3 + fdo + dofs)
                yield name, img.read(size)
        return

    for directory, _, files in os.walk(root):
        for name in sorted(files):
            if name.endswith('.szs'):
                path = os.path.join(directory, name)
                with open(path, 'rb') as fh:
                    yield name, fh.read()


def models(d: bytes) -> list[tuple[str, int]]:
    if d[:4] != b'CGFX':
        raise CgfxError('not CGFX')
    data = struct.unpack_from('<H', d, 6)[0]
    if d[data:data + 4] != b'DATA':
        raise CgfxError('DATA section missing')
    count = _u32(d, data + 8)
    return dict_entries(d, _ptr(d, data + 0xC)) if count else []


def model_materials(d: bytes, cmdl: int) -> list[tuple[str, int]]:
    if d[cmdl + 4:cmdl + 8] != b'CMDL':
        raise CgfxError(f'CMDL expected at 0x{cmdl:x}')
    if not _u32(d, cmdl + CMDL_MATERIALS):
        return []
    mats = dict_entries(d, _ptr(d, cmdl + CMDL_MATERIALS + 4))
    if len(mats) != _u32(d, cmdl + CMDL_MATERIALS):
        raise CgfxError('CMDL material count does not match the DICT')
    return mats


def validate(source: int, operand: int, combine: int, scale: int) -> list[str]:
    """Fields outside the PICA range = wrong offset or different layout."""
    bad = []
    for shift in (0, 4, 8, 16, 20, 24):
        if source >> shift & 0xF not in VALID_SOURCES:
            bad.append('source')
    if source & 0xF000F000 or operand & 0xFF000000 or combine & 0xFFF0FFF0 or scale & 0xFFFCFFFC:
        bad.append('reserved bits')
    for shift in (0, 4, 8):
        if operand >> shift & 0xF not in VALID_COLOR_OPERANDS or operand >> (12 + shift) & 0xF > 7:
            bad.append('operand')
    if (combine & 0xF) > 9 or (combine >> 16 & 0xF) > 9:
        bad.append('combine')
    if (scale & 3) == 3 or (scale >> 16 & 3) == 3:
        bad.append('scale')
    return bad


def material_registers(d: bytes, mtob: int, full_scene: bool = False,
                       lut_abs: dict[tuple[str, str], bool] | None = None) -> tuple[dict[int, int], bool, list[str]]:
    """PICA registers of the material, fragment lighting on, anomalies."""
    if d[mtob + 4:mtob + 8] != b'MTOB':
        raise CgfxError(f'MTOB expected at 0x{mtob:x}')
    anomalies: list[str] = []
    flags = _u32(d, mtob + MTOB_FLAGS)
    fs = _ptr(d, mtob + MTOB_FRAGSHADER)
    if not fs or fs + FS_TAIL + 0x20 > len(d):
        raise CgfxError('MTOB without fragment shader')
    regs: dict[int, int] = {}
    for stage, base in enumerate(STAGE_BASE):
        at = fs + FS_STAGES + stage * FS_STAGE_SIZE
        _, source, header, operand, combine, _, scale = struct.unpack_from('<7I', d, at)
        if header != 0x804F0000 | base:
            raise CgfxError(f'stage {stage} header = 0x{header:08x}')
        anomalies += validate(source, operand, combine, scale)
        regs[base], regs[base + 1], regs[base + 2], regs[base + 4] = source, operand, combine, scale
    tail = struct.unpack_from('<8I', d, fs + FS_TAIL)
    expected = (0x000F0104, 0x000F00FD, 0x000200E0, 0x000201C3)
    if tail[1::2] != expected:
        raise CgfxError('alpha test/buffer headers: ' + ' '.join(f'{h:08x}' for h in tail[1::2]))
    alpha, buffer = tail[0], tail[4]
    if buffer & ~0xFF00:
        anomalies.append('0xE0 outside byte 1')
    regs[0x0E0] = buffer & 0xFF00
    texture = 0
    for unit in range(3):
        if _u32(d, mtob + MTOB_MAPPERS + unit * 4):
            texture |= 1 << unit
    config = _u32(d, mtob + MTOB_TEXCOORD)
    if config not in TEXCOORD_CONFIG:
        anomalies.append('TexCoordConfig')
        config = 0
    tex2_coord1, proc_coord = TEXCOORD_CONFIG[config]
    if tex2_coord1 and texture & 4:
        texture |= 1 << 13
    if _u32(d, mtob + MTOB_PROCTEX):
        texture |= 1 << 10 | proc_coord << 8
        anomalies.append('procedural texture (regs 0xA8.. not emitted)')
    regs[0x080] = texture
    if alpha & ~0xFF71:
        anomalies.append('alpha test')
    if alpha & 1:
        regs[0x104] = alpha & 0xFF71
    is_lit = bool(flags & 1)
    if full_scene and is_lit:
        fs_fl, env_cfg, fresnel, bump_tex, bump_mode, recalc, _ = struct.unpack_from('<7I', d, fs + 0x10)
        not_recalc = 1 if (bump_mode != 0 and recalc == 0) else 0
        regs[0x08F] = 1
        regs[0x1C2] = 0
        regs[0x1C3] = ((fresnel & 3) << 2 | (env_cfg & 0xF) << 4 | (bump_tex & 3) << 22
                       | (bump_mode & 3) << 28 | not_recalc << 30 | (tail[6] & 0xFF00))
        regs[0x149] = 1 | ((fs_fl >> 3 & 1) << 2) | ((fs_fl >> 4 & 1) << 3)
        config1 = 0xFF00FFFF
        reg_abs, reg_inp, reg_scl = 0, 0, 0
        lut_p = _ptr(d, fs + 0x28)
        for slot_idx, (pica_slot, disable_bit) in enumerate(CGFX_LUT_SLOTS):
            slot_allowed = (
                bool(fs_fl & 2) if slot_idx == 3 else
                bool(fresnel) if slot_idx == 5 else
                bool(fs_fl & 4)
            )
            sp = _ptr(d, lut_p + slot_idx * 4) if (lut_p and slot_allowed) else 0
            if not sp:
                config1 |= 1 << disable_bit
                continue
            inp, scl = struct.unpack_from('<2I', d, sp)
            tname, cname = _name(d, sp + 0x10), _name(d, sp + 0x14)
            is_abs = bool(lut_abs and lut_abs.get((tname, cname), False))
            shift = pica_slot * 4
            reg_inp |= (inp & 7) << shift
            reg_scl |= (scl & 7) << shift
            if not is_abs:
                reg_abs |= 1 << (shift + 1)
        regs[0x1C4] = config1
        regs[0x1D0] = reg_abs
        regs[0x1D1] = reg_inp
        regs[0x1D2] = reg_scl
    return regs, is_lit, anomalies


def scan_cgfx(d: bytes, sink, full_scene: bool = False) -> int:
    """Calls sink(model, material, regs, lit, anomalies) for each MTOB; returns the model count."""
    found = 0
    lut_abs = luts_abs_map(d) if full_scene else None
    for model, cmdl in models(d):
        found += 1
        for material, mtob in model_materials(d, cmdl):
            regs, lit, anomalies = material_registers(d, mtob, full_scene=full_scene, lut_abs=lut_abs)
            sink(model, material, regs, lit, anomalies)
    return found


def tev_key(regs: dict[int, int]) -> tuple:
    return tuple(regs[b + k] for b in STAGE_BASE for k in (0, 1, 2, 4))


def active_stages(regs: dict[int, int]) -> int:
    """Stages that do something besides passing PREVIOUS along."""
    return sum(1 for b in STAGE_BASE
               if not (regs[b] & 0xF000F == 0xF000F and regs[b + 1] & 0xF00F == 0
                       and regs[b + 2] == 0 and regs[b + 4] == 0))


def _blank_tev(tex_mask: int = 0x7) -> dict[int, int]:
    regs: dict[int, int] = {0x080: tex_mask, 0x0E0: 0}
    for base in STAGE_BASE:
        regs[base], regs[base + 1], regs[base + 2], regs[base + 4] = 0x0FFF0FFF, 0, 0, 0
    return regs


def scan_code_bin(code_bytes: bytes, lit_configs: set[tuple[tuple[int, int], ...]], record) -> collections.Counter:
    """Extracts fixed combiners of nw::eft, nw::lyt, primitives and CFL Mii directly from code.bin."""
    stats: collections.Counter = collections.Counter()

    # 1. Structural table of 28 nw::eft particle combiners (stride 0x28: 0x804F00C0 + 0x802F00C8)
    eft_off = None
    for pos in range(0, len(code_bytes) - 28 * 0x28, 4):
        if (struct.unpack_from('<I', code_bytes, pos + 4)[0] == 0x804F00C0
                and struct.unpack_from('<I', code_bytes, pos + 28)[0] == 0x802F00C8
                and all(
                    struct.unpack_from('<I', code_bytes, pos + i * 0x28 + 4)[0] == 0x804F00C0
                    and struct.unpack_from('<I', code_bytes, pos + i * 0x28 + 28)[0] == 0x802F00C8
                    for i in range(1, 28))):
            eft_off = pos
            break
    if eft_off is None:
        raise CgfxError('table of 28 nw::eft combiners not found in code.bin')

    for idx in range(28):
        w = struct.unpack_from('<10I', code_bytes, eft_off + idx * 0x28)
        base = _blank_tev(0x7)
        base[0x0C0], base[0x0C1], base[0x0C2], base[0x0C4] = w[0], w[2], w[3], w[5]
        base[0x0C8], base[0x0C9], base[0x0CA], base[0x0CC] = w[6], w[8], w[9], 0
        stats['eft_templates'] += 1
        for e0 in (0, 5):
            for at in (0, 0x51, 0x61, 0x71, 0x21):
                r = dict(base)
                r[0x0E0] = e0
                if at:
                    r[0x104] = at
                record(r, False)

    # 2. Fixed nw::lyt templates (stages 1..5 / 3..5) and primitive fill
    lyt_templates: list[dict[int, int]] = []
    for d8_src in (0x0EE30EE3, 0x0FE30FE3):
        for d9 in (0x0, 0x1):
            for f1 in (0x1001, 0x1000):
                for f8_src in (0x0FF00FF0, 0x0EE00EE0):
                    r = _blank_tev(0x7)
                    r[0x0D8], r[0x0D9], r[0x0DA] = d8_src, d9, 0x00010001
                    r[0x0F0], r[0x0F1], r[0x0F2] = 0x0FE30FE3, f1, 0x00080008
                    r[0x0F8], r[0x0F9], r[0x0FA] = f8_src, 0, 0x00010001
                    lyt_templates.append(r)
    for d8_src in (0x0E3E0E3E, 0x0F3E0F3E):
        for f8_src in (0x0FF00FF0, 0x0EE00EE0):
            r = _blank_tev(0x7)
            r[0x0D8], r[0x0D9], r[0x0DA] = d8_src, 0x00010010, 0x00010001
            r[0x0F0], r[0x0F1], r[0x0F2] = 0x0F3E0F3E, 0, 0x00080008
            r[0x0F8], r[0x0F9], r[0x0FA] = f8_src, 0, 0x00010001
            lyt_templates.append(r)
    for d8_src in (0x0E430E43, 0x0F430F43):
        r = _blank_tev(0x7)
        r[0x0D8], r[0x0D9], r[0x0DA] = d8_src, 0x200, 0x00040004
        r[0x0F0], r[0x0F1], r[0x0F2] = 0x0FDE0FDE, 0, 0x00040004
        r[0x0F8], r[0x0F9], r[0x0FA] = 0x0FF00FF0, 0, 0x00010001
        lyt_templates.append(r)
    for c8_src in (0x0EE30EE3, 0x0FE30FE3):
        r = _blank_tev(0x7)
        r[0x0C8], r[0x0C9], r[0x0CA] = c8_src, 0x20, 0x00010001
        r[0x0D0], r[0x0D1], r[0x0D2] = 0x0FE40FE4, 0x000600C0, 0x00080008
        r[0x0D8], r[0x0D9], r[0x0DA] = 0x0FE50FE5, 0x00040080, 0x00080008
        r[0x0F0], r[0x0F1], r[0x0F2] = 0x0FDE0FDE, 0, 0x00040004
        r[0x0F8], r[0x0F9], r[0x0FA] = 0x0FF00FF0, 0, 0x00010001
        lyt_templates.append(r)
    for c0_src in (0x0EEE0EEE, 0x0EE00EEE, 0x0EEE0EE0, 0x0FF00FF0, 0x0FF30FF3):
        for tex_m in (0x0, 0x1, 0x7):
            r = _blank_tev(tex_m)
            r[0x0C0] = c0_src
            lyt_templates.append(r)

    stats['lyt_templates'] = len(lyt_templates)
    for tmpl in lyt_templates:
        c0_variants = [tmpl]
        if tmpl[0x0C0] == 0x0FFF0FFF:
            v2 = dict(tmpl)
            v2[0x0C0] = 0x0FF00FF0
            c0_variants.append(v2)
        for v in c0_variants:
            for e0 in (0, 5, 0x100):
                for at in (0, 0x51, 0x61):
                    r = dict(v)
                    r[0x0E0] = e0
                    if at:
                        r[0x104] = at
                    record(r, False)

    # 3. Mii CFL shaders (profile icon in the file selector: textured face and flat parts)
    cfl_lit_templates: list[tuple[dict[int, int], tuple[int, ...], tuple[int, ...]]] = []
    mii_tex = _blank_tev(0x7)
    mii_tex[0x0C0], mii_tex[0x0C1], mii_tex[0x0C2] = 0x0FF30FF3, 0, 0
    mii_tex[0x0C8], mii_tex[0x0C9], mii_tex[0x0CA] = 0x0FFF0FE1, 1, 1
    mii_tex[0x0D0], mii_tex[0x0D1], mii_tex[0x0D2] = 0x0FFF02DF, 1, 8
    mii_tex[0x0E0] = 0x100
    cfl_lit_templates.append((mii_tex, (0, 0x61), (1,)))

    mii_mod = _blank_tev(0x7)
    mii_mod[0x0C0], mii_mod[0x0C1], mii_tex_c2 = 0x0F300F31, 0, 0x00010001
    mii_mod[0x0C2] = mii_tex_c2
    mii_mod[0x0C8], mii_mod[0x0C9], mii_mod[0x0CA] = 0x0FFF0FF2, 0, 2
    cfl_lit_templates.append((mii_mod, (0, 0x61), (1,)))

    for c0_src, c2_op, lmodes in (
        (0x0FE00FE2, 0x00010002, (1, 0xD)),
        (0x0FF00F21, 0x00000002, (1,)),
        (0x0F300FFE, 0x00010000, (1,)),
    ):
        m = _blank_tev(0x7)
        m[0x0C0], m[0x0C2] = c0_src, c2_op
        cfl_lit_templates.append((m, (0,), lmodes))

    for base_mii, ats, lmodes in cfl_lit_templates:
        for e0_low in (0, 5):
            for at in ats:
                for lmode in lmodes:
                    for d0_abs in (0, 2):
                        r = dict(base_mii)
                        r[0x0E0] = (base_mii[0x0E0] & ~7) | e0_low
                        if at:
                            r[0x104] = at
                        r[0x08F], r[0x149], r[0x1C2], r[0x1C3] = 1, lmode, 0, 0
                        r[0x1C4], r[0x1D0], r[0x1D1], r[0x1D2] = 0xFF7EFFFF, d0_abs, 0, 0
                        record(r, True)
                        stats['cfl_mii'] += 1

    # 4. Primary color geometry (0xFF00FF0) drawn under CGFX scene light settings
    for lcfg in lit_configs:
        for e0 in (0, 5):
            for at in (0, 0x61):
                r = _blank_tev(0x7)
                r[0x0C0] = 0x0FF00FF0
                r[0x0E0] = e0
                if at:
                    r[0x104] = at
                for k, v in lcfg:
                    r[k] = v
                record(r, True)
                stats['prim_lit'] += 1

    return stats


def main() -> int:
    raw_argv = sys.argv[1:]
    pos_args: list[str] = []
    code_bin: str | None = None
    full_scene = False
    census = False
    idx = 0
    while idx < len(raw_argv):
        arg = raw_argv[idx]
        if arg == '--full-scene':
            full_scene = True
        elif arg == '--census':
            census = True
        elif arg == '--code-bin' and idx + 1 < len(raw_argv):
            code_bin = raw_argv[idx + 1]
            idx += 1
        elif arg.startswith('--code-bin='):
            code_bin = arg.split('=', 1)[1]
        elif arg.startswith('--'):
            print(f'unknown option: {arg}', file=sys.stderr)
            return 2
        else:
            pos_args.append(arg)
        idx += 1
    if len(pos_args) != 2:
        print('usage: cgfx_tev_registers.py <romfs-folder|romfs.bin> <output.txt> [--census] [--full-scene] [--code-bin <code.bin>]',
              file=sys.stderr)
        return 2
    root, output = pos_args
    unique: dict[tuple, dict[int, int]] = {}
    lit: set[tuple] = set()
    lit_configs: set[tuple[tuple[int, int], ...]] = set()
    tev: collections.Counter = collections.Counter()
    tev_lit: set[tuple] = set()
    anomalies: collections.Counter = collections.Counter()
    errors: list[str] = []
    totals = collections.Counter()

    def record(regs: dict[int, int], is_lit: bool) -> None:
        key = tuple(sorted(regs.items()))
        unique.setdefault(key, regs)
        if is_lit:
            lit.add(key)

    def sink(model, material, regs, is_lit, bad):
        variants = [regs]
        if full_scene and is_lit and regs.get(0x149, 1) != 1:
            plain_light = dict(regs)
            plain_light[0x149] = 1
            variants.append(plain_light)
        for base_regs in variants:
            record(base_regs, is_lit)
            if full_scene and is_lit:
                lit_configs.add(tuple(sorted((k, v) for k, v in base_regs.items() if k == 0x08F or k >= 0x140)))
            if full_scene:
                fog_regs = dict(base_regs)
                fog_regs[0x0E0] = (base_regs[0x0E0] & ~7) | 5
                record(fog_regs, is_lit)
                if code_bin is not None:
                    if is_lit:
                        for src_regs in (base_regs, fog_regs):
                            unlit_regs = {k: v for k, v in src_regs.items() if k < 0x140 and k != 0x08F}
                            record(unlit_regs, False)
                    elif 0x104 not in base_regs:
                        for src_regs in (base_regs, fog_regs):
                            for at in (0x51, 0x61):
                                at_regs = dict(src_regs)
                                at_regs[0x104] = at
                                record(at_regs, False)
        tev[tev_key(regs)] += 1
        totals['materials'] += 1
        if is_lit:
            tev_lit.add(tev_key(regs))
            totals['lit materials'] += 1
        for item in set(bad):
            anomalies[item] += 1

    for name, raw_szs in iter_szs_archives(root):
        try:
            # As ctr_narc.open_szs: an .szs may also hold the NARC uncompressed.
            packed = raw_szs[:4] == b'Yaz0'
            content = ctr_narc.narc(ctr_narc.yaz0(raw_szs) if packed else raw_szs)
        except (ValueError, IndexError, struct.error) as error:
            errors.append(f'{name}: {error}')
            continue
        for inner, blob in content:
            if blob[:4] != b'CGFX':
                continue
            totals['CGFX files'] += 1
            try:
                totals['models'] += scan_cgfx(blob, sink, full_scene=full_scene)
            except (CgfxError, IndexError, struct.error) as error:
                errors.append(f'{name}/{inner}: {error}')
    if code_bin is not None:
        with open(code_bin, 'rb') as cb_fh:
            cb_stats = scan_code_bin(cb_fh.read(), lit_configs, record)
        totals.update(cb_stats)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w') as f, open(output + '.luz', 'w') as luz:
        for index, (key, regs) in enumerate(unique.items()):
            f.write(f'm{index:04d} ' + ' '.join(f'{r:x}={v:x}' for r, v in sorted(regs.items())) + '\n')
            if key in lit:
                luz.write(f'm{index:04d}\n')
    print(f'{len(unique)} unique materials ({len(lit)} with fragment lighting), {len(errors)} failures')
    if census:
        print(', '.join(f'{k}={v}' for k, v in totals.items()))
        print(f'unique TEV programs (combiners only)={len(tev)} (with fragment lighting={len(tev_lit)})')
        print(f'TEV + textures + buffer + alpha test={len(unique)}')
        stages = collections.Counter(active_stages(dict(zip(
            [b + k for b in STAGE_BASE for k in (0, 1, 2, 4)], key))) for key in tev)
        print('active stages per program:', sorted(stages.items()))
        print('anomalies:', dict(anomalies) or 'none')
    for line in errors[:10]:
        print(' ', line)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
