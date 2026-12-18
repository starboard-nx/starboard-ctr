#!/usr/bin/env python3
"""extract_dump.py [--supported JSON] DUMP OUT_DIR: the files the port reads from the player's own
decrypted dump. extract_dump.py [--supported JSON] --check-only DUMP: only the checks, no files written.

DUMP is a decrypted .3ds/.cci cartridge image, a decrypted .cia (its first content), a decrypted
.cxi (a bare NCCH), or a folder that already holds code.bin (the decompressed ExeFS .code),
exheader.bin, romfs.bin and exefs/{icon,banner,logo}. Writes OUT_DIR/
code.bin, exheader.bin, romfs.bin, exefs/*, icon.jpg (the dump's own 48x48 icon at 256x256 for the
homebrew menu) and title.txt (the dump's English title), after checking the version against
supported.json: the --supported file (a game repo's list, as starboard-kit-tools extract-dump takes
it), else STARBOARD_SUPPORTED_JSON, else the kit's own. There is no decryption here: an encrypted
image is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools" / "sm3dl_release"))
import ctr_rom  # noqa: E402  (decrypted images only, no keys)

MEDIA_UNIT = 0x200


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OffsetView:
    """A read-only window of a file (a .cia's first content) for ctr_rom's readers."""

    def __init__(self, stream, base: int, size: int) -> None:
        self._stream, self._base, self._size, self._pos = stream, base, size, 0

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset if whence == 0 else (self._pos + offset if whence == 1 else self._size + offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, count: int = -1) -> bytes:
        count = self._size - self._pos if count < 0 else min(count, max(0, self._size - self._pos))
        self._stream.seek(self._base + self._pos)
        data = self._stream.read(count)
        self._pos += len(data)
        return data


def cia_first_content(stream, file_size: int) -> tuple[int, int]:
    """Offset and size of a CIA's first content (the application NCCH); refuses an encrypted one."""
    header = stream.read(0x20)
    if len(header) < 0x20:
        raise SystemExit("the .cia file is truncated (smaller than a CIA header)")
    header_size, _, _, cert_size, ticket_size, tmd_size, _, content_size = struct.unpack("<IHHIIIIQ", header)
    if header_size < 0x20:
        raise SystemExit("the .cia has an invalid header size")
    align = lambda value: (value + 63) & ~63  # noqa: E731
    tmd_offset = align(align(align(header_size) + cert_size) + ticket_size)
    content_offset = align(tmd_offset + tmd_size)
    if tmd_offset + 4 > file_size:
        raise SystemExit("the .cia is shorter than its title metadata")
    stream.seek(tmd_offset)
    signature_type = struct.unpack(">I", stream.read(4))[0]
    signature_sizes = {0x10000: 0x200 + 0x3C, 0x10001: 0x100 + 0x3C, 0x10002: 0x3C + 0x40,
                       0x10003: 0x200 + 0x3C, 0x10004: 0x100 + 0x3C, 0x10005: 0x3C + 0x40}
    if signature_type not in signature_sizes:
        raise SystemExit("the .cia has no readable title metadata")
    header_offset = tmd_offset + 4 + signature_sizes[signature_type]
    chunks = header_offset + 0xC4 + 64 * 0x24
    if chunks + 16 > file_size:
        raise SystemExit("the .cia is shorter than its content table")
    stream.seek(chunks)
    _, _, content_type, size = struct.unpack(">IHHQ", stream.read(16))
    if content_type & 1:
        raise SystemExit("this .cia is encrypted; the kit needs a decrypted dump (see kit/README.md)")
    if size == 0 or content_offset + size > file_size or size > content_size:
        raise SystemExit("the .cia is shorter than its first content")
    return content_offset, size


def extract_from_stream(stream, size: int, out: Path) -> None:
    """code.bin (decompressed), exheader.bin, romfs.bin and the other ExeFS sections of an
    NCSD or NCCH image read through `stream` (decrypted images only, ctr_rom's readers)."""
    out.mkdir(parents=True)
    layout = ctr_rom._find_title_layout(stream, size)
    (out / "exheader.bin").write_bytes(ctr_rom._read_exact(stream, layout.exheader_offset, ctr_rom.EXHEADER_SIZE, "ExHeader"))
    code = ctr_rom._read_exact(stream, layout.code_offset, layout.code_size, "ExeFS .code")
    (out / "code.bin").write_bytes(ctr_rom.decompress_exefs_code(code) if layout.compressed_code else code)
    ctr_rom._copy_region(
        stream, layout.romfs_offset, layout.romfs_size, out / "romfs.bin", compute_sha256=False
    )
    stream.seek(layout.partition_base)
    ncch = stream.read(0x200)
    exefs_offset = layout.partition_base + struct.unpack_from("<I", ncch, 0x1A0)[0] * MEDIA_UNIT
    stream.seek(exefs_offset)
    header = stream.read(0x200)
    (out / "exefs").mkdir(parents=True, exist_ok=True)
    for index in range(10):
        name, offset, length = struct.unpack_from("<8sII", header, index * 16)
        name = name.rstrip(b"\0").decode("ascii", "replace")
        if not name or length == 0 or name == ".code" or "/" in name or "\\" in name or name in {".", ".."}:
            continue
        if exefs_offset + 0x200 + offset + length > size:
            raise SystemExit(f"ExeFS section '{name}' extends past the end of the image")
        stream.seek(exefs_offset + 0x200 + offset)
        (out / "exefs" / name).write_bytes(stream.read(length))


def write_icon_and_title(out: Path) -> None:
    icon_path = out / "exefs" / "icon"
    if not icon_path.is_file():
        raise SystemExit("the dump has no ExeFS icon file (exefs/icon)")
    smdh = icon_path.read_bytes()
    if len(smdh) < 0x24C0 + 48 * 48 * 2 or smdh[:4] != b"SMDH":
        raise SystemExit("the dump's icon has no valid SMDH header")
    title = smdh[8 + 0x200:8 + 0x200 + 0x80].decode("utf-16-le").split("\0")[0].strip()
    (out / "title.txt").write_text(title.title() if title.isupper() else title)
    # The large icon: 48x48 RGB565 in 8x8 tiles, pixels of a tile in Morton order.
    data = smdh[0x24C0:0x24C0 + 48 * 48 * 2]
    pixels = [(0, 0, 0)] * (48 * 48)
    index = 0
    for tile_y in range(0, 48, 8):
        for tile_x in range(0, 48, 8):
            for morton in range(64):
                x = sum(((morton >> (2 * bit)) & 1) << bit for bit in range(3))
                y = sum(((morton >> (2 * bit + 1)) & 1) << bit for bit in range(3))
                value = struct.unpack_from("<H", data, index * 2)[0]
                index += 1
                r, g, b = (value >> 11) & 31, (value >> 5) & 63, value & 31
                pixels[(tile_y + y) * 48 + tile_x + x] = (r * 255 // 31, g * 255 // 63, b * 255 // 31)
    from PIL import Image
    image = Image.new("RGB", (48, 48))
    image.putdata(pixels)
    image.resize((256, 256), Image.LANCZOS).save(out / "icon.jpg", quality=92)


def release_regions_from_smdh(smdh: bytes) -> str:
    """The regions the game's icon data (SMDH) names, for a clearer message about versions."""
    if smdh[:4] != b"SMDH" or len(smdh) < 0x201C:
        return ""
    flags = int.from_bytes(smdh[0x2018:0x201C], "little")
    if flags == 0x7FFFFFFF:
        return "region free"
    names = [name for bit, name in ((0, "Japan"), (1, "North America"), (2, "Europe"), (3, "Australia"),
                                    (4, "China"), (5, "Korea"), (6, "Taiwan")) if flags & (1 << bit)]
    return ", ".join(names)


def release_regions(out: Path) -> str:
    """The regions the game's icon data (SMDH) names, for a clearer message about versions."""
    try:
        return release_regions_from_smdh((out / "exefs" / "icon").read_bytes())
    except OSError:
        return ""


def program_id_from_exheader(exheader: bytes) -> int | None:
    """The program ID at the start of the ExHeader's access control info (0x200); None if unset."""
    if len(exheader) < 0x208:
        return None
    return struct.unpack_from("<Q", exheader, 0x200)[0] or None


def non_game_title_kind(program_id: int) -> str | None:
    """What a non-game program ID names (its high 32 bits); None for a game application."""
    high = program_id >> 32
    if high == 0x00040000:
        return None
    return {
        0x0004000E: "an update package",
        0x0004008C: "downloadable content (DLC)",
        0x00040002: "a demo",
        0x00040001: "a Download Play child",
    }.get(high, "not a game application")


# Set by --supported (main).
SUPPORTED_OVERRIDE: Path | None = None


def _verify_supported_hashes(code_hash: str, exheader_hash: str, regions: str = "",
                             program_id: int | None = None) -> dict:
    # A game repo's own list (--supported, or kit/build.sh's STARBOARD_SUPPORTED_JSON); this kit's otherwise.
    supported_path = SUPPORTED_OVERRIDE or Path(os.environ.get("STARBOARD_SUPPORTED_JSON") or HERE / "supported.json")
    supported_doc = json.loads(supported_path.read_text())
    supported = supported_doc.get("versions") or supported_doc.get("supported_versions") or []
    match = [
        v for v in supported
        if v["code_sha256"].lower() == code_hash.lower()
        and v["exheader_sha256"].lower() == exheader_hash.lower()
    ]
    if not match and program_id is not None and non_game_title_kind(program_id) is None:
        pid_hex = f"{program_id:016X}"
        match = [
            v for v in supported
            if v["code_sha256"].lower() == code_hash.lower()
            and pid_hex in v["name"].upper()
        ]
    if not match:
        names = "supported: " + "; ".join(v["name"] for v in supported)
        kind = non_game_title_kind(program_id) if program_id is not None else None
        if kind is not None:
            raise SystemExit(f"this file is {kind} (title {program_id:016X}), not the game itself: use a dump "
                             f"of the game cartridge or of the installed game;\n{names}")
        which = f"the release for {regions}" if regions else "this release"
        title = f", title {program_id:016X}" if program_id is not None else ""
        raise SystemExit(f"this copy of the game is {which}{title}, which is not supported yet "
                         f"(code.bin sha256 {code_hash}, exheader.bin sha256 {exheader_hash});\n{names}")
    return match[0]


def _check_icon_smdh(smdh: bytes) -> None:
    if len(smdh) < 0x24C0 + 48 * 48 * 2 or smdh[:4] != b"SMDH":
        raise SystemExit("the dump's icon has no valid SMDH header")


def check_only(dump: Path) -> int:
    """Fast stdlib-only pre-flight check (no Pillow, no disk writes): validates container,
    decryption, icon SMDH header, and supported.json SHA-256 before downloading the container."""
    if not dump.exists():
        raise SystemExit(f"no such file or folder: {dump}")
    if dump.is_file() and dump.suffix.lower() in {".zip", ".7z", ".rar", ".gz", ".tar", ".xz"}:
        raise SystemExit(f"{dump.name} is a compressed archive; extract it first "
                         "(the kit needs a decrypted .3ds, .cci, .cia, .cxi, or folder)")
    if dump.is_dir():
        for name in ("code.bin", "exheader.bin", "romfs.bin"):
            if not (dump / name).is_file():
                raise SystemExit(f"{dump} has no {name}")
        if not (dump / "exefs").is_dir():
            raise SystemExit(f"{dump} has no exefs/ folder")
        icon_path = dump / "exefs" / "icon"
        if not icon_path.is_file():
            raise SystemExit("the dump has no ExeFS icon file (exefs/icon)")
        icon_bytes = icon_path.read_bytes()
        _check_icon_smdh(icon_bytes)
        regions = release_regions_from_smdh(icon_bytes)
        code_hash = sha256(dump / "code.bin")
        exheader_hash = sha256(dump / "exheader.bin")
        program_id = program_id_from_exheader((dump / "exheader.bin").read_bytes())
    else:
        try:
            with dump.open("rb") as raw_stream:
                size = dump.stat().st_size
                if dump.suffix.lower() == ".cia":
                    base, length = cia_first_content(raw_stream, size)
                    stream, stream_size = OffsetView(raw_stream, base, length), length
                else:
                    stream, stream_size = raw_stream, size
                layout = ctr_rom._find_title_layout(stream, stream_size)
                exheader_bytes = ctr_rom._read_exact(
                    stream, layout.exheader_offset, ctr_rom.EXHEADER_SIZE, "ExHeader")
                raw_code = ctr_rom._read_exact(
                    stream, layout.code_offset, layout.code_size, "ExeFS .code")
                code_bytes = ctr_rom.decompress_exefs_code(raw_code) if layout.compressed_code else raw_code
                # Verify ExeFS contains a readable SMDH icon.
                stream.seek(layout.partition_base)
                ncch = stream.read(0x200)
                exefs_offset = layout.partition_base + struct.unpack_from("<I", ncch, 0x1A0)[0] * MEDIA_UNIT
                stream.seek(exefs_offset)
                header = stream.read(0x200)
                icon_bytes = None
                for index in range(10):
                    name, offset, length = struct.unpack_from("<8sII", header, index * 16)
                    if name.rstrip(b"\0") == b"icon" and length > 0:
                        if exefs_offset + 0x200 + offset + length > stream_size:
                            raise SystemExit("ExeFS icon extends past the end of the image")
                        stream.seek(exefs_offset + 0x200 + offset)
                        icon_bytes = stream.read(length)
                        break
                if icon_bytes is None:
                    raise SystemExit("the dump has no ExeFS icon file (exefs/icon)")
                _check_icon_smdh(icon_bytes)
                regions = release_regions_from_smdh(icon_bytes)
                code_hash = hashlib.sha256(code_bytes).hexdigest()
                exheader_hash = hashlib.sha256(exheader_bytes).hexdigest()
                program_id = program_id_from_exheader(exheader_bytes)
        except ctr_rom.CtrRomError as error:
            raise SystemExit(f"cannot read {dump}: {error}\n(the kit needs a decrypted .3ds, .cci, .cia "
                             "or .cxi; see kit/README.md)")
    match = _verify_supported_hashes(code_hash, exheader_hash, regions, program_id)
    print(f"dump check ok: {match['name']}")
    return 0


def _dump_fingerprint(dump: Path) -> dict:
    """Fast fingerprint of the input dump (stat + sampled header/tail hash) for rebuild caching."""
    if dump.is_dir():
        entries = {}
        for rel in ("code.bin", "exheader.bin", "romfs.bin"):
            p = dump / rel
            if not p.is_file():
                return {"kind": "invalid"}
            st = p.stat()
            entries[rel] = [st.st_size, st.st_mtime_ns]
        exefs_dir = dump / "exefs"
        if not exefs_dir.is_dir():
            return {"kind": "invalid"}
        for child in sorted(exefs_dir.iterdir()):
            if child.is_file():
                st = child.stat()
                entries[f"exefs/{child.name}"] = [st.st_size, st.st_mtime_ns]
        if "exefs/icon" not in entries:
            return {"kind": "invalid"}
        return {"kind": "dir", "entries": entries}
    st = dump.stat()
    digest = hashlib.sha256()
    with dump.open("rb") as stream:
        digest.update(stream.read(65536))
        if st.st_size > 65536:
            stream.seek(max(0, st.st_size - 65536))
            digest.update(stream.read(65536))
    return {
        "kind": "file",
        "suffix": dump.suffix.lower(),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sample_sha256": digest.hexdigest(),
    }


def _can_reuse_extraction(dump: Path, out: Path, fp: dict) -> dict | None:
    stamp_path = out / ".extract-stamp.json"
    if not stamp_path.is_file():
        return None
    for req in ("code.bin", "exheader.bin", "romfs.bin", "exefs/icon", "icon.jpg", "title.txt"):
        if not (out / req).is_file():
            return None
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if stamp.get("source") != fp:
        return None
    code_hash = stamp.get("code_sha256", "")
    exheader_hash = stamp.get("exheader_sha256", "")
    if sha256(out / "code.bin") != code_hash or sha256(out / "exheader.bin") != exheader_hash:
        return None
    program_id = program_id_from_exheader((out / "exheader.bin").read_bytes())
    try:
        match = _verify_supported_hashes(code_hash, exheader_hash, program_id=program_id)
    except SystemExit:
        return None
    return match


def main() -> int:
    global SUPPORTED_OVERRIDE
    args = sys.argv[1:]
    check = False
    # The options come first, in any order, as kit/inside.sh and kit/build.sh pass them.
    while args and args[0] in ("--check-only", "--supported"):
        if args[0] == "--check-only":
            check = True
            args = args[1:]
        elif len(args) >= 2:
            SUPPORTED_OVERRIDE = Path(args[1]).expanduser()
            args = args[2:]
        else:
            break
    if check and len(args) == 1:
        return check_only(Path(args[0]).expanduser())
    if check or len(args) != 2:
        print(__doc__)
        return 64
    dump, out = Path(args[0]).expanduser(), Path(args[1]).expanduser()
    if not dump.exists():
        raise SystemExit(f"no such file or folder: {dump}")
    if dump.resolve() == out.resolve():
        raise SystemExit(f"output directory cannot be the same as the input dump: {dump}")
    if dump.is_file() and dump.suffix.lower() in {".zip", ".7z", ".rar", ".gz", ".tar", ".xz"}:
        raise SystemExit(f"{dump.name} is a compressed archive; extract it first "
                         "(the kit needs a decrypted .3ds, .cci, .cia, .cxi, or folder)")
    fp = _dump_fingerprint(dump)
    reused = _can_reuse_extraction(dump, out, fp)
    if reused is not None:
        print(f"dump: {reused['name']}, title '{(out / 'title.txt').read_text()}' (reused)")
        return 0
    if out.exists():
        shutil.rmtree(out)
    if dump.is_dir():
        for name in ("code.bin", "exheader.bin", "romfs.bin"):
            if not (dump / name).is_file():
                raise SystemExit(f"{dump} has no {name}")
        if not (dump / "exefs").is_dir():
            raise SystemExit(f"{dump} has no exefs/ folder")
        out.mkdir(parents=True)
        for name in ("code.bin", "exheader.bin", "romfs.bin"):
            shutil.copyfile(dump / name, out / name)
        (out / "exefs").mkdir()
        for child in sorted((dump / "exefs").iterdir()):
            if child.is_file():
                shutil.copyfile(child, out / "exefs" / child.name)
    else:
        try:
            with dump.open("rb") as stream:
                size = dump.stat().st_size
                if dump.suffix.lower() == ".cia":
                    base, length = cia_first_content(stream, size)
                    extract_from_stream(OffsetView(stream, base, length), length, out)
                else:
                    extract_from_stream(stream, size, out)
        except ctr_rom.CtrRomError as error:
            shutil.rmtree(out, ignore_errors=True)
            raise SystemExit(f"cannot read {dump}: {error}\n(the kit needs a decrypted .3ds, .cci, .cia "
                             "or .cxi; see kit/README.md)")
        except SystemExit:
            shutil.rmtree(out, ignore_errors=True)
            raise
    code, exheader = sha256(out / "code.bin"), sha256(out / "exheader.bin")
    try:
        match = _verify_supported_hashes(code, exheader, release_regions(out),
                                         program_id_from_exheader((out / "exheader.bin").read_bytes()))
    except SystemExit:
        shutil.rmtree(out, ignore_errors=True)
        raise
    write_icon_and_title(out)
    (out / ".extract-stamp.json").write_text(
        json.dumps({"source": fp, "code_sha256": code, "exheader_sha256": exheader}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"dump: {match['name']}, title '{(out / 'title.txt').read_text()}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
