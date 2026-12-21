#!/usr/bin/env python3
"""Day-1 3DS layout inventory tool for Starboard ports.

Scans an extracted RomFS directory, SARC/SZS archive, or individual .bclyt /
.bflyt file and reports every layout's target screen size (400x240 top vs
320x240 bottom), texture list (txl1), and computed screen-space bounding boxes
for all named panes (pan1/pic1/txt1/wnd1/bnd1/prt1) in top-left pixel coords.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def decompress_yaz0(data: bytes) -> bytes:
    if len(data) < 16 or data[:4] != b"Yaz0":
        return data
    uncompressed_size = struct.unpack_from(">I", data, 4)[0]
    out = bytearray(uncompressed_size)
    src = 16
    dst = 0
    src_len = len(data)
    while dst < uncompressed_size and src < src_len:
        flags = data[src]
        src += 1
        for bit in range(7, -1, -1):
            if dst >= uncompressed_size or src >= src_len:
                break
            if (flags >> bit) & 1:
                out[dst] = data[src]
                dst += 1
                src += 1
            else:
                if src + 1 >= src_len:
                    break
                b0 = data[src]
                b1 = data[src + 1]
                src += 2
                dist = (((b0 & 0x0F) << 8) | b1) + 1
                n = b0 >> 4
                if n == 0:
                    if src >= src_len:
                        break
                    count = data[src] + 0x12
                    src += 1
                else:
                    count = n + 2
                ref = dst - dist
                if ref < 0:
                    break
                for _ in range(count):
                    if dst >= uncompressed_size:
                        break
                    out[dst] = out[ref]
                    dst += 1
                    ref += 1
    return bytes(out[:dst])


def unpack_sarc(data: bytes) -> List[Tuple[str, bytes]]:
    if len(data) < 20 or data[:4] != b"SARC":
        return []
    bom = struct.unpack_from(">H", data, 6)[0]
    endian = "<" if bom == 0xFFFE else ">"
    header_size = struct.unpack_from(endian + "H", data, 4)[0]
    data_offset = struct.unpack_from(endian + "I", data, 12)[0]
    sfat_off = header_size
    if sfat_off + 12 > len(data) or data[sfat_off : sfat_off + 4] != b"SFAT":
        return []
    sfat_hdr_size, node_count = struct.unpack_from(endian + "HH", data, sfat_off + 4)
    nodes_off = sfat_off + sfat_hdr_size
    sfnt_off = nodes_off + node_count * 16
    names_base = None
    if sfnt_off + 8 <= len(data) and data[sfnt_off : sfnt_off + 4] == b"SFNT":
        sfnt_hdr = struct.unpack_from(endian + "H", data, sfnt_off + 4)[0]
        names_base = sfnt_off + sfnt_hdr

    entries: List[Tuple[str, bytes]] = []
    for i in range(node_count):
        off = nodes_off + i * 16
        if off + 16 > len(data):
            break
        name_hash, flags_and_name, start_rel, end_rel = struct.unpack_from(
            endian + "IIII", data, off
        )
        has_name = (flags_and_name & 0x01000000) != 0
        if has_name and names_base is not None:
            name_off = names_base + (flags_and_name & 0x00FFFFFF) * 4
            nul = data.find(b"\x00", name_off)
            if nul != -1:
                name = data[name_off:nul].decode("utf-8", errors="replace")
            else:
                name = f"hash_{name_hash:08x}"
        else:
            name = f"hash_{name_hash:08x}"
        s = data_offset + start_rel
        e = data_offset + end_rel
        if 0 <= s <= e <= len(data):
            entries.append((name, data[s:e]))
    return entries


def unpack_narc(data: bytes) -> List[Tuple[str, bytes]]:
    if len(data) < 16 or data[:4] != b"NARC":
        return []
    endian = "<" if data[4:6] == b"\xfe\xff" else ">"
    hdr_size = struct.unpack_from(endian + "H", data, 12)[0]
    pos = hdr_size
    fat_entries: List[Tuple[int, int]] = []
    names: List[str] = []
    gmif_data_off = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4]
        sec_size = struct.unpack_from(endian + "I", data, pos + 4)[0]
        if sec_size < 8 or pos + sec_size > len(data):
            break
        if magic in (b"BTAF", b"FATB") and sec_size >= 12:
            count = struct.unpack_from(endian + "H", data, pos + 8)[0]
            for i in range(count):
                off = pos + 12 + i * 8
                if off + 8 <= pos + sec_size:
                    s, e = struct.unpack_from(endian + "II", data, off)
                    fat_entries.append((s, e))
        elif magic in (b"BTNF", b"FNTB") and sec_size >= 16:
            # Parse root directory sub-table (entry 0) for filenames when present.
            base = pos + 8
            sub_off, first_id, dir_count = struct.unpack_from(endian + "IHH", data, base)
            dir_names: Dict[int, str] = {}
            def walk_fnt(d_idx: int, prefix: str) -> None:
                ent_off = base + d_idx * 8
                if ent_off + 8 > pos + sec_size:
                    return
                so, fid, _ = struct.unpack_from(endian + "IHH", data, ent_off)
                p = base + so
                cur_id = fid
                while p < pos + sec_size:
                    tag = data[p]
                    p += 1
                    if tag == 0:
                        break
                    is_dir = (tag & 0x80) != 0
                    nlen = tag & 0x7F
                    nm = data[p : p + nlen].decode("utf-8", errors="replace")
                    p += nlen
                    full = f"{prefix}/{nm}" if prefix else nm
                    if is_dir:
                        sub_id = struct.unpack_from(endian + "H", data, p)[0] & 0x0FFF
                        p += 2
                        walk_fnt(sub_id, full)
                    else:
                        dir_names[cur_id] = full
                        cur_id += 1
            if dir_count > 0 and base + sub_off < pos + sec_size:
                walk_fnt(0, "")
            names = [dir_names.get(i, f"file_{i:03d}") for i in range(len(fat_entries))]
        elif magic in (b"GMIF", b"FIMG"):
            gmif_data_off = pos + 8
        pos += sec_size
    out: List[Tuple[str, bytes]] = []
    for i, (s, e) in enumerate(fat_entries):
        a = gmif_data_off + s
        b = gmif_data_off + e
        if 0 <= a <= b <= len(data):
            nm = names[i] if i < len(names) else f"file_{i:03d}"
            out.append((nm, data[a:b]))
    return out


def read_cstr(buf: bytes, offset: int, max_len: int) -> str:
    chunk = buf[offset : offset + max_len]
    nul = chunk.find(b"\x00")
    if nul != -1:
        chunk = chunk[:nul]
    return chunk.decode("utf-8", errors="replace")


@dataclass
class PaneInfo:
    kind: str
    name: str
    parent: str
    visible: bool
    alpha: int
    x: float
    y: float
    w: float
    h: float
    left: float
    top: float
    right: float
    bottom: float


@dataclass
class LayoutReport:
    source: str
    magic: str
    width: float
    height: float
    screen: str
    textures: List[str] = field(default_factory=list)
    panes: List[PaneInfo] = field(default_factory=list)


def classify_screen(w: float, h: float) -> str:
    if abs(w - 320.0) <= 2.0 and abs(h - 240.0) <= 2.0:
        return "bottom"
    if abs(w - 400.0) <= 2.0 and abs(h - 240.0) <= 2.0:
        return "top"
    return f"other({int(round(w))}x{int(round(h))})"


def parse_layout(data: bytes, source: str) -> Optional[LayoutReport]:
    if len(data) < 20:
        return None
    magic = data[:4]
    if magic not in (b"CLYT", b"FLYT"):
        return None
    endian = "<" if data[4:6] == b"\xff\xfe" else ">"
    header_size = struct.unpack_from(endian + "H", data, 6)[0]
    section_count = struct.unpack_from(endian + "H", data, 16)[0]
    is_flyt = magic == b"FLYT"

    width = 0.0
    height = 0.0
    textures: List[str] = []
    panes: List[PaneInfo] = []

    # Stack of (name, world_cx, world_cy, world_sx, world_sy, visible)
    # Nintendo CLYT/FLYT root origin is layout center with +Y up.
    stack: List[Tuple[str, float, float, float, float, bool]] = []
    last_pane_state: Optional[Tuple[str, float, float, float, float, bool]] = None

    pos = header_size
    for _ in range(section_count):
        if pos + 8 > len(data):
            break
        sec_magic = data[pos : pos + 4].decode("ascii", errors="replace")
        sec_size = struct.unpack_from(endian + "I", data, pos + 4)[0]
        if sec_size < 8 or pos + sec_size > len(data):
            break
        body = data[pos + 8 : pos + sec_size]

        if sec_magic == "lyt1" and len(body) >= 12:
            # 1 byte originType + 3 pad, then float width, float height
            width, height = struct.unpack_from(endian + "ff", body, 4)
        elif sec_magic == "txl1" and len(body) >= 4:
            tex_count = struct.unpack_from(endian + "H", body, 0)[0]
            table_base = 4
            for i in range(tex_count):
                if table_base + (i + 1) * 4 > len(body):
                    break
                rel = struct.unpack_from(endian + "I", body, table_base + i * 4)[0]
                str_off = table_base + rel
                if str_off < len(body):
                    nul = body.find(b"\x00", str_off)
                    s = body[str_off : (nul if nul != -1 else len(body))].decode(
                        "utf-8", errors="replace"
                    )
                    textures.append(s)
        elif sec_magic == "pas1":
            if last_pane_state is not None:
                stack.append(last_pane_state)
        elif sec_magic == "pae1":
            if stack:
                stack.pop()
        elif sec_magic in ("pan1", "pic1", "txt1", "wnd1", "bnd1", "prt1"):
            # Common Pane header layout:
            # CLYT: flags(1), origin(1), alpha(1), pad(1), name(16), userData(8),
            #       tx,ty,tz(12), rx,ry,rz(12), sx,sy(8), w,h(8) => 68 bytes
            # FLYT: flags(1), origin(1), alpha(1), magFlags(1), name(24), userData(8),
            #       tx,ty,tz(12), rx,ry,rz(12), sx,sy(8), w,h(8) => 76 bytes
            name_len = 24 if is_flyt else 16
            min_len = 4 + name_len + 8 + 40
            if len(body) >= min_len:
                flags = body[0]
                origin = body[1]
                alpha = body[2]
                name = read_cstr(body, 4, name_len)
                tf_off = 4 + name_len + 8
                tx, ty, _tz, _rx, _ry, _rz, sx, sy, pw, ph = struct.unpack_from(
                    endian + "10f", body, tf_off
                )
                if stack:
                    parent_name, px, py, psx, psy, pvis = stack[-1]
                else:
                    parent_name, px, py, psx, psy, pvis = ("", 0.0, 0.0, 1.0, 1.0, True)
                vis = pvis and ((flags & 1) != 0)
                wx = px + tx * psx
                wy = py + ty * psy
                wsx = psx * sx
                wsy = psy * sy
                draw_w = abs(pw * wsx)
                draw_h = abs(ph * wsy)

                # Convert layout-center (+Y up) to top-left screen pixels (+Y down).
                anchor_x = (width * 0.5) + wx
                anchor_y = (height * 0.5) - wy
                if is_flyt:
                    # FLYT origin bits: low 2 bits = H (0=Center, 1=Left, 2=Right),
                    # next 2 bits = V (0=Center, 1=Top, 2=Bottom).
                    ox = origin & 0x03
                    oy = (origin >> 2) & 0x03
                    if ox == 1:
                        left = anchor_x
                    elif ox == 2:
                        left = anchor_x - draw_w
                    else:
                        left = anchor_x - draw_w * 0.5
                    if oy == 1:
                        top = anchor_y
                    elif oy == 2:
                        top = anchor_y - draw_h
                    else:
                        top = anchor_y - draw_h * 0.5
                else:
                    # CLYT origin: 0..8 = row*3 + col (col: 0=Left, 1=Center, 2=Right;
                    # row: 0=Top, 1=Center, 2=Bottom).
                    ox = origin % 3
                    oy = origin // 3
                    if ox == 0:
                        left = anchor_x
                    elif ox == 2:
                        left = anchor_x - draw_w
                    else:
                        left = anchor_x - draw_w * 0.5
                    if oy == 0:
                        top = anchor_y
                    elif oy == 2:
                        top = anchor_y - draw_h
                    else:
                        top = anchor_y - draw_h * 0.5

                panes.append(
                    PaneInfo(
                        kind=sec_magic,
                        name=name,
                        parent=parent_name,
                        visible=vis,
                        alpha=alpha,
                        x=round(anchor_x, 2),
                        y=round(anchor_y, 2),
                        w=round(draw_w, 2),
                        h=round(draw_h, 2),
                        left=round(left, 2),
                        top=round(top, 2),
                        right=round(left + draw_w, 2),
                        bottom=round(top + draw_h, 2),
                    )
                )
                last_pane_state = (name, wx, wy, wsx, wsy, vis)

        pos += sec_size

    return LayoutReport(
        source=source,
        magic=magic.decode("ascii"),
        width=width,
        height=height,
        screen=classify_screen(width, height),
        textures=textures,
        panes=panes,
    )


def scan_bytes(data: bytes, source: str, out: List[LayoutReport], depth: int = 0) -> None:
    if depth > 4 or len(data) < 16:
        return
    if data[:4] == b"Yaz0":
        data = decompress_yaz0(data)
        if len(data) < 16:
            return
    magic = data[:4]
    if magic in (b"CLYT", b"FLYT"):
        rep = parse_layout(data, source)
        if rep is not None:
            out.append(rep)
    elif magic == b"SARC":
        for name, sub in unpack_sarc(data):
            scan_bytes(sub, f"{source}::{name}", out, depth + 1)
    elif magic == b"NARC":
        for name, sub in unpack_narc(data):
            scan_bytes(sub, f"{source}::{name}", out, depth + 1)


UI_PATH_HINTS = (
    "layout", "lyt", "ui", "hud", "menu", "boot", "font", "msg", "screen", "title", "map", "sys", "common"
)


def looks_like_ui_archive(rel_path: str, filename: str) -> bool:
    low_fn = filename.lower()
    if low_fn.endswith((".bclyt", ".bflyt", ".lyt")):
        return True
    low_rel = rel_path.lower()
    return any(tok in low_rel for tok in UI_PATH_HINTS)


def scan_ivfc_romfs(path: str, out: List[LayoutReport], all_files: bool = False) -> bool:
    with open(path, "rb") as f:
        head = f.read(0x60)
        if len(head) < 0x60 or head[:4] != b"IVFC":
            return False
        mhs = struct.unpack_from("<I", head, 0x08)[0]
        bb = struct.unpack_from("<I", head, 0x4C)[0]
        if bb >= 31:
            return False
        block_mask = (1 << bb) - 1
        l3 = (0x60 + mhs + block_mask) & ~block_mask
        f.seek(l3)
        l3_hdr = f.read(40)
        if len(l3_hdr) < 40:
            return False
        dmo, dml = struct.unpack_from("<II", l3_hdr, 12)
        fmo, fml, fdo = struct.unpack_from("<III", l3_hdr, 28)
        f.seek(l3 + dmo)
        dirmeta = f.read(dml)
        f.seek(l3 + fmo)
        filemeta = f.read(fml)

        k_invalid = 0xFFFFFFFF

        def walk_dir(dir_off: int, prefix: str) -> None:
            while dir_off != k_invalid and dir_off + 24 <= len(dirmeta):
                _parent, sibling, child_dir, child_file, _hash, name_len = struct.unpack_from(
                    "<IIIIII", dirmeta, dir_off
                )
                name = dirmeta[dir_off + 24 : dir_off + 24 + name_len].decode("utf-16-le", errors="replace")
                cur = f"{prefix}/{name}" if (prefix and name) else (name or prefix)

                fo = child_file
                while fo != k_invalid and fo + 32 <= len(filemeta):
                    _fp, fsib, foff, fsize, _fhash, fnlen = struct.unpack_from("<IIQQII", filemeta, fo)
                    fname = filemeta[fo + 32 : fo + 32 + fnlen].decode("utf-16-le", errors="replace")
                    low = fname.lower()
                    if (
                        fsize >= 16
                        and fsize <= 64 * 1024 * 1024
                        and low.endswith((".bclyt", ".bflyt", ".szs", ".arc", ".sarc", ".lyt"))
                    ):
                        full_rel = f"{cur}/{fname}" if cur else fname
                        if not all_files and not looks_like_ui_archive(full_rel, fname):
                            fo = fsib
                            continue
                        f.seek(l3 + fdo + foff)
                        magic = f.read(4)
                        if magic in (b"Yaz0", b"SARC", b"CLYT", b"FLYT"):
                            raw = magic + f.read(fsize - 4)
                            scan_bytes(raw, full_rel, out)
                    fo = fsib

                if child_dir != k_invalid:
                    walk_dir(child_dir, cur)
                dir_off = sibling

        walk_dir(0, "")
    return True


def scan_path(path: str, out: List[LayoutReport], all_files: bool = False) -> None:
    if os.path.isfile(path):
        with open(path, "rb") as f:
            head = f.read(4)
        if head == b"IVFC":
            scan_ivfc_romfs(path, out, all_files=all_files)
            return
        with open(path, "rb") as f:
            raw = f.read()
        scan_bytes(raw, path, out)
        return
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for fn in sorted(files):
            low = fn.lower()
            if not low.endswith((".bclyt", ".bflyt", ".szs", ".arc", ".sarc", ".bclim", ".lyt")):
                continue
            if low.endswith(".bclim"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, path)
            try:
                if os.path.getsize(full) > 64 * 1024 * 1024:
                    continue
                with open(full, "rb") as f:
                    head = f.read(4)
                    if head not in (b"Yaz0", b"SARC", b"CLYT", b"FLYT"):
                        continue
                    raw = head + f.read()
                scan_bytes(raw, rel, out)
            except OSError:
                continue


def main() -> int:
    ap = argparse.ArgumentParser(description="Inventory 3DS .bclyt/.bflyt UI layouts.")
    ap.add_argument("paths", nargs="+", help="RomFS directories, .szs/.arc files, or .bclyt/.bflyt files")
    ap.add_argument("--screen", choices=("all", "bottom", "top"), default="all", help="Filter by screen")
    ap.add_argument("--visible-only", action="store_true", help="Only print initially visible panes")
    ap.add_argument("--json", dest="json_out", help="Write full structured JSON report to path")
    ap.add_argument("--all-files", action="store_true", help="Scan every .szs/.arc in RomFS (slower)")
    ap.add_argument("--max-panes", type=int, default=40, help="Max panes printed per layout in text mode")
    args = ap.parse_args()

    reports: List[LayoutReport] = []
    for p in args.paths:
        scan_path(p, reports, all_files=args.all_files)

    if args.screen != "all":
        reports = [r for r in reports if r.screen == args.screen]

    if args.json_out:
        payload = [
            {
                "source": r.source,
                "magic": r.magic,
                "width": r.width,
                "height": r.height,
                "screen": r.screen,
                "textures": r.textures,
                "panes": [p.__dict__ for p in r.panes if (not args.visible_only or p.visible)],
            }
            for r in reports
        ]
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    by_screen: Dict[str, int] = {}
    for r in reports:
        by_screen[r.screen] = by_screen.get(r.screen, 0) + 1
    print(f"# 3DS Layout Inventory: {len(reports)} layout(s) {by_screen}")
    for r in reports:
        shown = [p for p in r.panes if (not args.visible_only or p.visible) and (p.w > 0 or p.h > 0)]
        print(
            f"\n## [{r.screen}] {r.source} ({r.magic} {int(r.width)}x{int(r.height)}, "
            f"{len(r.textures)} textures, {len(shown)} sized panes)"
        )
        if r.textures:
            preview = ", ".join(r.textures[:12])
            if len(r.textures) > 12:
                preview += f", ... (+{len(r.textures) - 12})"
            print(f"Textures: {preview}")
        for p in shown[: args.max_panes]:
            vis_tag = "V" if p.visible else "H"
            print(
                f"  [{vis_tag}] {p.kind:4s} {p.name:28s} rect=[{p.left:6.1f}, {p.top:6.1f}, {p.right:6.1f}, {p.bottom:6.1f}] "
                f"({p.w:5.1f}x{p.h:5.1f}) a={p.alpha}"
            )
        if len(shown) > args.max_panes:
            print(f"  ... (+{len(shown) - args.max_panes} more panes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
