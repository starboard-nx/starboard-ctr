#!/usr/bin/env python3
"""Tests of build_process_manifest.py's memory layout: it comes from the exheader's Old 3DS
system mode (byte 0x20E, bits 4-7), not from the New 3DS mode in byte 0x20D.
Run: python3 tools/sm3dl/native_a32_runtime/test_build_process_manifest.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_process_manifest import ctr_memory_layout  # noqa: E402

PROD = (0, 0x0400_0000, 0x02C0_0000, 0x0140_0000)


def exheader_with_modes(flag2: int, flag0: int) -> bytes:
    exheader = bytearray(0x400)
    exheader[0x20D] = flag2
    exheader[0x20E] = flag0
    return bytes(exheader)


class MemoryLayoutTests(unittest.TestCase):
    def test_old_3ds_mode_is_used(self):
        # Standard Old 3DS mode 0 with affinity mask 1.
        self.assertEqual(ctr_memory_layout(exheader_with_modes(0, 0x04)), PROD)
        # Dual-mode header: New 3DS mode 1 (124 MB) next to Old 3DS mode 0.
        self.assertEqual(ctr_memory_layout(exheader_with_modes(1, 0x04)), PROD)
        # The low bits of flag0 (ideal processor, affinity mask) are not part of the mode.
        self.assertEqual(ctr_memory_layout(exheader_with_modes(0, 0x2F)),
                         (2, 0x0600_0000, 0x00C0_0000, 0x0140_0000))
        self.assertEqual(ctr_memory_layout(exheader_with_modes(2, 0x50)),
                         (5, 0x0200_0000, 0x04C0_0000, 0x0140_0000))

    def test_unused_and_unsupported_modes_fail(self):
        with self.assertRaisesRegex(ValueError, "unused CTR memory mode 1"):
            ctr_memory_layout(exheader_with_modes(0, 0x10))
        with self.assertRaisesRegex(ValueError, "unsupported CTR memory mode 8"):
            ctr_memory_layout(exheader_with_modes(0, 0x80))


if __name__ == "__main__":
    unittest.main()
