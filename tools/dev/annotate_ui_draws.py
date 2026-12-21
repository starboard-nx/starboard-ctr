#!/usr/bin/env python3
"""Render numbered bounding boxes from logs/ui_draws.jsonl onto a PNG screenshot
and print a compact LLM-readable table of every 2D draw in that frame.

Zero external dependencies (pure Python 3 stdlib PNG codec + 5x7 bitmap font).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from typing import Dict, List, Optional, Tuple


# Compact 5x7 font for digits and basic tags (columns 0..4, 7 rows).
FONT_5X7: Dict[str, List[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
}

ACTION_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "keep": (0, 220, 255),
    "relocate": (80, 255, 80),
    "lift": (255, 220, 40),
    "subtitle": (255, 160, 40),
    "dialog": (220, 120, 255),
    "modal_panel": (255, 100, 200),
    "suppress": (255, 60, 60),
    "drop_right_eye": (140, 140, 140),
    "lower_keep": (100, 180, 255),
}


def decode_png_rgb(path: str) -> Tuple[int, int, bytearray]:
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    pos = 8
    w = h = bit_depth = colour_type = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack_from(">I4s", raw, pos)
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, colour_type = struct.unpack_from(">IIBB", chunk, 0)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or colour_type not in (2, 6):
        raise ValueError(f"Unsupported PNG format bit_depth={bit_depth} colour_type={colour_type}")
    bpp = 3 if colour_type == 2 else 4
    stride = w * bpp
    decomp = zlib.decompress(bytes(idat))
    recon = bytearray(h * stride)
    in_pos = 0
    for y in range(h):
        flt = decomp[in_pos]
        in_pos += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        for x in range(stride):
            val = decomp[in_pos]
            in_pos += 1
            a = recon[row_start + x - bpp] if x >= bpp else 0
            b = recon[prev_start + x] if y > 0 else 0
            c = recon[prev_start + x - bpp] if (y > 0 and x >= bpp) else 0
            if flt == 0:
                p = val
            elif flt == 1:
                p = (val + a) & 0xFF
            elif flt == 2:
                p = (val + b) & 0xFF
            elif flt == 3:
                p = (val + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                pa = abs(b - c)
                pb = abs(a - c)
                pc = abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                p = (val + pr) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter {flt}")
            recon[row_start + x] = p
    if bpp == 3:
        return w, h, recon
    rgb = bytearray(w * h * 3)
    for i in range(w * h):
        rgb[i * 3 : i * 3 + 3] = recon[i * 4 : i * 4 + 3]
    return w, h, rgb


def encode_png_rgb(path: str, w: int, h: int, rgb: bytearray) -> None:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = w * 3
    for y in range(h):
        raw_rows.append(0)
        raw_rows.extend(rgb[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), 6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def set_px(rgb: bytearray, w: int, h: int, x: int, y: int, col: Tuple[int, int, int]) -> None:
    if 0 <= x < w and 0 <= y < h:
        off = (y * w + x) * 3
        rgb[off] = col[0]
        rgb[off + 1] = col[1]
        rgb[off + 2] = col[2]


def draw_rect(
    rgb: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int]
) -> None:
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w - 1, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h - 1, y1))
    if x1 <= x0 or y1 <= y0:
        return
    for t in range(2):
        for x in range(x0, x1 + 1):
            set_px(rgb, w, h, x, y0 + t, col)
            set_px(rgb, w, h, x, y1 - t, col)
        for y in range(y0, y1 + 1):
            set_px(rgb, w, h, x0 + t, y, col)
            set_px(rgb, w, h, x1 - t, y, col)


def draw_label(
    rgb: bytearray, w: int, h: int, x: int, y: int, text: str, col: Tuple[int, int, int]
) -> None:
    scale = 2
    pad = 2
    box_w = len(text) * 6 * scale + pad * 2
    box_h = 7 * scale + pad * 2
    x = max(0, min(w - box_w - 1, x))
    y = max(0, min(h - box_h - 1, y))
    for yy in range(y, min(h, y + box_h)):
        for xx in range(x, min(w, x + box_w)):
            set_px(rgb, w, h, xx, yy, (12, 12, 16))
    cx = x + pad
    for ch in text:
        glyph = FONT_5X7.get(ch.upper())
        if glyph:
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                set_px(rgb, w, h, cx + gx * scale + sx, y + pad + gy * scale + sy, col)
        cx += 6 * scale


def map_rect_to_png(
    rec: dict, img_w: int, img_h: int
) -> Optional[Tuple[int, int, int, int]]:
    # Prefer destination upper-screen rect if present; otherwise src rect.
    is_lower = rec.get("pass") == "lower"
    rect = rec.get("dst") or rec.get("src")
    if not rect or len(rect) != 4:
        return None
    l, t, r, b = rect
    if rec.get("dst"):
        # Upper-screen logical coords are 400x240 stretched/anchored on 16:9.
        wide_side = rec.get("wide_side", 0.0)
        wide_factor = (img_w / float(img_h)) / (400.0 / 240.0)
        canvas_w = 400.0 * wide_factor
        if rec.get("wide_stretch"):
            sx = img_w / 400.0
            ox = 0.0
        else:
            sx = img_w / canvas_w
            if wide_side < -0.5:
                ox = 0.0
            elif wide_side > 0.5:
                ox = img_w - 400.0 * sx
            else:
                ox = (img_w - 400.0 * sx) * 0.5
        sy = img_h / 240.0
        return (int(round(ox + l * sx)), int(round(t * sy)), int(round(ox + r * sx)), int(round(b * sy)))
    if is_lower:
        sx = img_w / 320.0
        sy = img_h / 240.0
        return (int(round(l * sx)), int(round(t * sy)), int(round(r * sx)), int(round(b * sy)))
    sx = img_w / 400.0
    sy = img_h / 240.0
    return (int(round(l * sx)), int(round(t * sy)), int(round(r * sx)), int(round(b * sy)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarise and annotate logs/ui_draws.jsonl.")
    ap.add_argument("--draws", required=True, help="Path to ui_draws.jsonl")
    ap.add_argument("--frame", type=int, default=-1, help="Frame number to inspect (-1 = last dumped)")
    ap.add_argument("--pass", dest="pass_filter", choices=("all", "upper", "lower"), default="all")
    ap.add_argument("--include-3d", action="store_true", help="Include 3D perspective draws")
    ap.add_argument("--png", help="Optional input screenshot PNG to annotate")
    ap.add_argument("--out-png", help="Output annotated PNG path")
    args = ap.parse_args()

    records: List[dict] = []
    with open(args.draws, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        print("No valid records found in", args.draws, file=sys.stderr)
        return 1

    frames = sorted({r.get("frame", 0) for r in records})
    target_frame = frames[-1] if args.frame < 0 else args.frame
    selected = [
        r
        for r in records
        if r.get("frame") == target_frame
        and (args.pass_filter == "all" or r.get("pass") == args.pass_filter)
        and (args.include_3d or not r.get("is_3d", False))
    ]

    print(f"# UI Draws Frame {target_frame} (available frames: {frames[:12]}, showing {len(selected)} 2D draws)")
    print("| # | pass | action | rule | src [l,t,r,b] | size | dst [l,t,r,b] | tex | vtx | d | b |")
    print("|---:|:---|:---|---:|:---|---:|:---|:---|---:|:---:|:---:|")
    for idx, r in enumerate(selected):
        s = r.get("src", [0, 0, 0, 0])
        d = r.get("dst")
        src_str = f"[{s[0]:.1f},{s[1]:.1f},{s[2]:.1f},{s[3]:.1f}]"
        sz_str = f"{s[2]-s[0]:.1f}x{s[3]-s[1]:.1f}"
        dst_str = f"[{d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.1f}]" if d else "-"
        tex_str = f"{r.get('tex0_w',0)}x{r.get('tex0_h',0)}"
        if r.get("tex0_addr"):
            tex_str += f"@{r['tex0_addr']}"
        print(
            f"| {idx} | {r.get('pass','?')} | {r.get('action','?')} | {r.get('rule',-1)} | "
            f"{src_str} | {sz_str} | {dst_str} | {tex_str} | {r.get('vtx',0)} | "
            f"{'Y' if r.get('depth') else 'N'} | {'Y' if r.get('blend') else 'N'} |"
        )

    if args.png and args.out_png:
        w, h, rgb = decode_png_rgb(args.png)
        for idx, r in enumerate(selected):
            box = map_rect_to_png(r, w, h)
            if box is None:
                continue
            col = ACTION_COLOURS.get(r.get("action", ""), (255, 255, 255))
            draw_rect(rgb, w, h, box[0], box[1], box[2], box[3], col)
            tag = f"{'L' if r.get('pass') == 'lower' else 'U'}{idx}"
            draw_label(rgb, w, h, box[0] + 2, box[1] + 2, tag, col)
        encode_png_rgb(args.out_png, w, h, rgb)
        print(f"\nAnnotated PNG written to: {args.out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
