#!/usr/bin/env python3
"""Analyze an SBURST01 burst capture for frame glitches, shimmer and duplicates.

Pure Python standard library. PIL is only needed for --export-png.

SBURST01 layout (little endian), see
runtime/three_ds_recomp/include/fast/backends/gfx_deko3d_burst_recorder.h:

    0   char[8]  magic "SBURST01"
    8   u32      version (1)
    12  u32      width
    16  u32      height
    20  u32      pixelFormat (1 = RGBA8)
    24  u32      frameCount
    28  u32      droppedCount
    32  u32      metaCapacity (>= frameCount)
    36  u32      reserved (0)
    40  metaCapacity * {u64 frameIndex, f32 busyMs, u32 flags}
    ..  frameCount raw RGBA8 frames, top row first

All metrics run on 8-bit luma, over triplets of frames (prev, cur, next)
whose frame indices are consecutive; triplets across a dropped frame are
skipped and counted.

  a) 1-frame glitch: per pixel
         g = max(0, min(|cur - prev|, |cur - next|) - |next - prev|)
     A pixel is a glitch pixel when g > glitch threshold: the frame differs
     from both neighbours while the neighbours agree with each other.
     Reported per frame: fraction of glitch pixels and the largest cluster of
     edge-connected 8x8 blocks holding glitch pixels. A frame offends when
     that cluster holds at least --min-cluster-pixels glitch pixels.

  b) Temporal shimmer: a sign flip is a pixel whose luma steps one way and
     then back, both steps above the shimmer threshold. Flips only count in
     8x8 blocks that are otherwise static over the triplet (block mean luma
     moves by at most --static-threshold). Reported: mean flip rate (flips
     per pixel per triplet) over all blocks and the top blocks.

  c) Duplicate frames: a stored frame byte-identical to the one before it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple

MAGIC = b"SBURST01"
VERSION = 1
PIXEL_FORMAT_RGBA8 = 1
HEADER_STRUCT = struct.Struct("<8sIIIIIIII")
META_STRUCT = struct.Struct("<QfI")
HEADER_BYTES = HEADER_STRUCT.size
META_BYTES = META_STRUCT.size
MAX_DIMENSION = 8192
MAX_FRAMES = 65536
BLOCK = 8

FLAG_HALF_SCALE = 1 << 0
FLAG_AFTER_DROP = 1 << 1

DEFAULT_GLITCH_THRESHOLD = 24
DEFAULT_SHIMMER_THRESHOLD = 24
DEFAULT_STATIC_THRESHOLD = 4.0
DEFAULT_MIN_CLUSTER_PIXELS = 16
DEFAULT_SHIMMER_MIN_RATE = 0.25
DEFAULT_TOP = 8

assert HEADER_BYTES == 40 and META_BYTES == 16

BlockMap = Dict[Tuple[int, int], int]


class BurstFormatError(ValueError):
    """The input is not a well-formed SBURST01 file."""


@dataclass(frozen=True)
class FrameMeta:
    frame_index: int
    busy_ms: float
    flags: int


class BurstFile:
    """Random access to the frames of an SBURST01 stream."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(0)
        raw = stream.read(HEADER_BYTES)
        if len(raw) != HEADER_BYTES:
            raise BurstFormatError("file shorter than the %d byte header" % HEADER_BYTES)
        (magic, version, width, height, pixel_format, frame_count, dropped_count, meta_capacity,
         reserved) = HEADER_STRUCT.unpack(raw)
        if magic != MAGIC:
            raise BurstFormatError("bad magic %r" % (magic,))
        if version != VERSION:
            raise BurstFormatError("unsupported version %d" % version)
        if pixel_format != PIXEL_FORMAT_RGBA8:
            raise BurstFormatError("unsupported pixel format %d" % pixel_format)
        if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION):
            raise BurstFormatError("bad dimensions %dx%d" % (width, height))
        if meta_capacity > MAX_FRAMES or frame_count > meta_capacity:
            raise BurstFormatError("bad frame count %d (meta capacity %d)" % (frame_count, meta_capacity))
        if reserved != 0:
            raise BurstFormatError("reserved header field is not zero")
        self.width = width
        self.height = height
        self.frame_count = frame_count
        self.dropped_count = dropped_count
        self.meta_capacity = meta_capacity
        self.frame_bytes = width * height * 4
        self._data_offset = HEADER_BYTES + META_BYTES * meta_capacity
        expected = self._data_offset + self.frame_bytes * frame_count
        if size != expected:
            raise BurstFormatError("file is %d bytes, expected %d" % (size, expected))
        table = stream.read(META_BYTES * meta_capacity)
        if len(table) != META_BYTES * meta_capacity:
            raise BurstFormatError("truncated meta table")
        self.metas: List[FrameMeta] = []
        for i in range(frame_count):
            meta = FrameMeta(*META_STRUCT.unpack_from(table, i * META_BYTES))
            if self.metas and meta.frame_index <= self.metas[-1].frame_index:
                raise BurstFormatError("frame indices do not rise at entry %d" % i)
            self.metas.append(meta)
        if any(table[frame_count * META_BYTES:]):
            raise BurstFormatError("unused meta entries are not zero")

    def frame_rgba(self, position: int) -> bytes:
        if not 0 <= position < self.frame_count:
            raise IndexError("frame position %d out of range" % position)
        self._stream.seek(self._data_offset + self.frame_bytes * position)
        data = self._stream.read(self.frame_bytes)
        if len(data) != self.frame_bytes:
            raise BurstFormatError("truncated frame %d" % position)
        return data

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> "BurstFile":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_burst(path: str) -> BurstFile:
    stream = open(path, "rb")
    try:
        return BurstFile(stream)
    except Exception:
        stream.close()
        raise


def parse_burst_bytes(data: bytes) -> BurstFile:
    return BurstFile(io.BytesIO(data))


def build_burst(
    width: int,
    height: int,
    frames: Sequence[bytes],
    metas: Optional[Sequence[FrameMeta]] = None,
    dropped_count: int = 0,
    meta_capacity: Optional[int] = None,
) -> bytes:
    """Serialize RGBA8 frames to SBURST01 (used by tests and tooling)."""
    if metas is None:
        metas = [FrameMeta(i, 0.0, 0) for i in range(len(frames))]
    if len(metas) != len(frames):
        raise ValueError("one meta entry per frame is required")
    capacity = len(frames) if meta_capacity is None else meta_capacity
    if capacity < len(frames):
        raise ValueError("meta capacity below frame count")
    frame_bytes = width * height * 4
    out = [HEADER_STRUCT.pack(MAGIC, VERSION, width, height, PIXEL_FORMAT_RGBA8, len(frames), dropped_count,
                              capacity, 0)]
    for meta in metas:
        out.append(META_STRUCT.pack(meta.frame_index, meta.busy_ms, meta.flags))
    out.append(bytes(META_BYTES * (capacity - len(frames))))
    for frame in frames:
        if len(frame) != frame_bytes:
            raise ValueError("frame is %d bytes, expected %d" % (len(frame), frame_bytes))
        out.append(bytes(frame))
    return b"".join(out)


def luma_plane(rgba: bytes) -> bytes:
    """8-bit BT.601 luma, rounded: (77 R + 150 G + 29 B + 128) >> 8."""
    return bytes(
        (77 * r + 150 * g + 29 * b + 128) >> 8 for r, g, b in zip(rgba[0::4], rgba[1::4], rgba[2::4])
    )


def _scan_triplet(
    prev: bytes, cur: bytes, nxt: bytes, width: int, height: int, glitch_threshold: int, shimmer_threshold: int
) -> Tuple[BlockMap, BlockMap]:
    """Per 8x8 block: glitch pixel count and sign-flip pixel count.

    Both metrics only fire where cur is a temporal extreme (above both
    neighbours or below both), so one pass finds the candidates for both.
    """
    low = min(glitch_threshold, shimmer_threshold)
    glitch: BlockMap = {}
    flips: BlockMap = {}
    for y in range(height):
        start = y * width
        end = start + width
        row_prev = prev[start:end]
        row_cur = cur[start:end]
        if row_prev == row_cur:
            continue
        row_next = nxt[start:end]
        if row_cur == row_next:
            continue
        block_y = y // BLOCK
        for x, (a, b, c) in enumerate(zip(row_prev, row_cur, row_next)):
            d1 = b - a
            if -low <= d1 <= low:
                continue
            d2 = b - c
            if d1 > 0:
                if d2 <= low:
                    continue
                smaller = d1 if d1 < d2 else d2
            else:
                if d2 >= -low:
                    continue
                smaller = -d1 if d1 > d2 else -d2
            key = (x // BLOCK, block_y)
            if smaller - abs(c - a) > glitch_threshold:
                glitch[key] = glitch.get(key, 0) + 1
            if smaller > shimmer_threshold:
                flips[key] = flips.get(key, 0) + 1
    return glitch, flips


def _block_rect(block: Tuple[int, int], width: int, height: int) -> Tuple[int, int, int, int]:
    x0 = block[0] * BLOCK
    y0 = block[1] * BLOCK
    return x0, y0, min(x0 + BLOCK, width), min(y0 + BLOCK, height)


def _block_sum(plane: bytes, width: int, rect: Tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = rect
    return sum(sum(plane[y * width + x0:y * width + x1]) for y in range(y0, y1))


def _largest_cluster(blocks: BlockMap) -> Optional[dict]:
    """Largest group (by glitch pixels) of edge-connected flagged blocks."""
    best: Optional[dict] = None
    seen = set()
    for start in sorted(blocks):
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        members = []
        while stack:
            bx, by = stack.pop()
            members.append((bx, by))
            for neighbour in ((bx + 1, by), (bx - 1, by), (bx, by + 1), (bx, by - 1)):
                if neighbour in blocks and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        pixels = sum(blocks[m] for m in members)
        if best is None or pixels > best["pixels"]:
            peak = min(members, key=lambda m: (-blocks[m], m[1], m[0]))
            best = {
                "blocks": len(members),
                "pixels": pixels,
                "block_x0": min(m[0] for m in members),
                "block_y0": min(m[1] for m in members),
                "block_x1": max(m[0] for m in members),
                "block_y1": max(m[1] for m in members),
                "peak_block": [peak[0], peak[1]],
                "peak_block_pixels": blocks[peak],
                "x": peak[0] * BLOCK,
                "y": peak[1] * BLOCK,
            }
    return best


def analyze(
    burst: BurstFile,
    glitch_threshold: int = DEFAULT_GLITCH_THRESHOLD,
    shimmer_threshold: int = DEFAULT_SHIMMER_THRESHOLD,
    static_threshold: float = DEFAULT_STATIC_THRESHOLD,
    min_cluster_pixels: int = DEFAULT_MIN_CLUSTER_PIXELS,
    shimmer_min_rate: float = DEFAULT_SHIMMER_MIN_RATE,
    top: int = DEFAULT_TOP,
) -> dict:
    width = burst.width
    height = burst.height
    pixels_per_frame = width * height
    blocks_x = (width + BLOCK - 1) // BLOCK
    blocks_y = (height + BLOCK - 1) // BLOCK
    block_total = blocks_x * blocks_y

    duplicates: List[int] = []
    glitch_frames: List[dict] = []
    offending: List[int] = []
    static_flips: BlockMap = {}
    fraction_sum = 0.0
    max_fraction = 0.0
    evaluated = 0
    skipped = 0

    prev_rgba: Optional[bytes] = None
    window: List[Tuple[int, bytes]] = []
    for position in range(burst.frame_count):
        rgba = burst.frame_rgba(position)
        frame_index = burst.metas[position].frame_index
        if prev_rgba is not None and rgba == prev_rgba:
            duplicates.append(frame_index)
            plane = window[-1][1]
        else:
            plane = luma_plane(rgba)
        prev_rgba = rgba
        window.append((frame_index, plane))
        if len(window) > 3:
            window.pop(0)
        if len(window) < 3:
            continue
        (index_a, plane_a), (index_b, plane_b), (index_c, plane_c) = window
        if index_b - index_a != 1 or index_c - index_b != 1:
            skipped += 1
            continue
        evaluated += 1
        glitch_blocks, flip_blocks = _scan_triplet(
            plane_a, plane_b, plane_c, width, height, glitch_threshold, shimmer_threshold
        )
        if glitch_blocks:
            glitch_pixels = sum(glitch_blocks.values())
            fraction = glitch_pixels / pixels_per_frame
            fraction_sum += fraction
            max_fraction = max(max_fraction, fraction)
            cluster = _largest_cluster(glitch_blocks)
            assert cluster is not None
            is_offender = cluster["pixels"] >= min_cluster_pixels
            if is_offender:
                offending.append(index_b)
            glitch_frames.append({
                "frame_index": index_b,
                "position": position - 1,
                "pixels": glitch_pixels,
                "fraction": fraction,
                "offending": is_offender,
                "largest_cluster": cluster,
            })
        for block, count in flip_blocks.items():
            rect = _block_rect(block, width, height)
            sums = [_block_sum(p, width, rect) for p in (plane_a, plane_b, plane_c)]
            area = (rect[2] - rect[0]) * (rect[3] - rect[1])
            if max(sums) - min(sums) <= static_threshold * area:
                static_flips[block] = static_flips.get(block, 0) + count

    block_rates = []
    for block, count in static_flips.items():
        rect = _block_rect(block, width, height)
        area = (rect[2] - rect[0]) * (rect[3] - rect[1])
        block_rates.append((count / (area * evaluated), block, count))
    block_rates.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
    mean_flip_rate = sum(rate for rate, _block, _count in block_rates) / block_total if block_rates else 0.0

    busy = [meta.busy_ms for meta in burst.metas]
    return {
        "format": MAGIC.decode("ascii"),
        "width": width,
        "height": height,
        "frame_count": burst.frame_count,
        "dropped_count": burst.dropped_count,
        "first_frame_index": burst.metas[0].frame_index if burst.metas else None,
        "last_frame_index": burst.metas[-1].frame_index if burst.metas else None,
        "thresholds": {
            "glitch": glitch_threshold,
            "shimmer": shimmer_threshold,
            "static": static_threshold,
            "min_cluster_pixels": min_cluster_pixels,
            "shimmer_min_rate": shimmer_min_rate,
        },
        "glitch": {
            "evaluated_triplets": evaluated,
            "skipped_triplets": skipped,
            "max_fraction": max_fraction,
            "mean_fraction": fraction_sum / evaluated if evaluated else 0.0,
            "offending_frames": offending,
            "frames": glitch_frames,
        },
        "shimmer": {
            "evaluated_triplets": evaluated,
            "block_count": block_total,
            "mean_flip_rate": mean_flip_rate,
            "shimmering_blocks": sum(1 for rate, _block, _count in block_rates if rate >= shimmer_min_rate),
            "top_blocks": [
                {
                    "block_x": block[0],
                    "block_y": block[1],
                    "x": block[0] * BLOCK,
                    "y": block[1] * BLOCK,
                    "flips": count,
                    "flip_rate": rate,
                }
                for rate, block, count in block_rates[:max(top, 0)]
            ],
        },
        "duplicates": {
            "count": len(duplicates),
            "frame_indices": duplicates,
        },
        "busy_ms": {
            "mean": sum(busy) / len(busy) if busy else 0.0,
            "max": max(busy) if busy else 0.0,
        },
    }


def format_summary(report: dict, top: int = DEFAULT_TOP) -> str:
    glitch = report["glitch"]
    shimmer = report["shimmer"]
    duplicates = report["duplicates"]
    lines = [
        "%s %dx%d frames=%d (indices %s..%s) dropped=%d" % (
            report["format"], report["width"], report["height"], report["frame_count"],
            report["first_frame_index"], report["last_frame_index"], report["dropped_count"]),
        "glitch: triplets=%d skipped=%d max_fraction=%.6f mean_fraction=%.6f offending_frames=%d" % (
            glitch["evaluated_triplets"], glitch["skipped_triplets"], glitch["max_fraction"],
            glitch["mean_fraction"], len(glitch["offending_frames"])),
    ]
    offenders = [frame for frame in glitch["frames"] if frame["offending"]]
    offenders.sort(key=lambda frame: (-frame["largest_cluster"]["pixels"], frame["frame_index"]))
    for frame in offenders[:max(top, 0)]:
        cluster = frame["largest_cluster"]
        lines.append("  frame %d: fraction=%.6f cluster=%dpx/%dblk peak_block=(%d,%d) px=(%d,%d)" % (
            frame["frame_index"], frame["fraction"], cluster["pixels"], cluster["blocks"],
            cluster["peak_block"][0], cluster["peak_block"][1], cluster["x"], cluster["y"]))
    if len(offenders) > max(top, 0):
        lines.append("  ... %d more offending frames" % (len(offenders) - max(top, 0)))
    lines.append("shimmer: mean_flip_rate=%.6f shimmering_blocks=%d of %d" % (
        shimmer["mean_flip_rate"], shimmer["shimmering_blocks"], shimmer["block_count"]))
    for block in shimmer["top_blocks"]:
        lines.append("  block (%d,%d) px=(%d,%d): flip_rate=%.4f" % (
            block["block_x"], block["block_y"], block["x"], block["y"], block["flip_rate"]))
    shown = ", ".join(str(index) for index in duplicates["frame_indices"][:16])
    if duplicates["count"] > 16:
        shown += ", ..."
    lines.append("duplicates: %d%s" % (duplicates["count"], " (frames %s)" % shown if shown else ""))
    lines.append("busy_ms: mean=%.3f max=%.3f" % (report["busy_ms"]["mean"], report["busy_ms"]["max"]))
    return "\n".join(lines)


def export_png(burst: BurstFile, out_dir: str, positions: Sequence[int]) -> List[str]:
    """Write the given frame positions as PNG files. Needs PIL."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("PNG export needs PIL (pip install Pillow)") from exc
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for position in sorted(set(positions)):
        if not 0 <= position < burst.frame_count:
            continue
        image = Image.frombytes("RGBA", (burst.width, burst.height), burst.frame_rgba(position))
        path = os.path.join(out_dir, "frame_%08d.png" % burst.metas[position].frame_index)
        image.save(path)
        written.append(path)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze an SBURST01 burst capture.")
    parser.add_argument("capture", help="SBURST01 file")
    parser.add_argument("--json", metavar="PATH", help="write the full JSON report here ('-' for stdout)")
    parser.add_argument("--glitch-threshold", type=int, default=DEFAULT_GLITCH_THRESHOLD)
    parser.add_argument("--shimmer-threshold", type=int, default=DEFAULT_SHIMMER_THRESHOLD)
    parser.add_argument("--static-threshold", type=float, default=DEFAULT_STATIC_THRESHOLD)
    parser.add_argument("--min-cluster-pixels", type=int, default=DEFAULT_MIN_CLUSTER_PIXELS)
    parser.add_argument("--shimmer-min-rate", type=float, default=DEFAULT_SHIMMER_MIN_RATE)
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="blocks / frames listed in the summary")
    parser.add_argument("--export-png", metavar="DIR",
                        help="write offending frames and their neighbours as PNG (needs PIL)")
    parser.add_argument("--export-all", action="store_true", help="with --export-png: write every frame")
    parser.add_argument("--fail-on-findings", action="store_true",
                        help="exit 3 when a frame offends or a block shimmers")
    parser.add_argument("--quiet", action="store_true", help="no text summary")
    args = parser.parse_args(argv)

    try:
        burst = open_burst(args.capture)
    except (OSError, BurstFormatError) as exc:
        print("error: %s: %s" % (args.capture, exc), file=sys.stderr)
        return 2
    with burst:
        report = analyze(
            burst,
            glitch_threshold=args.glitch_threshold,
            shimmer_threshold=args.shimmer_threshold,
            static_threshold=args.static_threshold,
            min_cluster_pixels=args.min_cluster_pixels,
            shimmer_min_rate=args.shimmer_min_rate,
            top=args.top,
        )
        if args.export_png:
            if args.export_all:
                positions = list(range(burst.frame_count))
            else:
                positions = []
                for frame in report["glitch"]["frames"]:
                    if frame["offending"]:
                        positions.extend((frame["position"] - 1, frame["position"], frame["position"] + 1))
            try:
                written = export_png(burst, args.export_png, positions)
            except RuntimeError as exc:
                print("error: %s" % exc, file=sys.stderr)
                return 2
            if not args.quiet:
                print("exported %d PNG frames to %s" % (len(written), args.export_png))

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json == "-":
        print(text)
    elif args.json:
        with open(args.json, "w", encoding="ascii") as handle:
            handle.write(text + "\n")
    if not args.quiet and args.json != "-":
        print(format_summary(report, args.top))
    if args.fail_on_findings and (report["glitch"]["offending_frames"] or report["shimmer"]["shimmering_blocks"]):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
