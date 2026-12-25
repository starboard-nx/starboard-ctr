#!/usr/bin/env python3
"""Unit tests for CMake/StarboardSwitchVersion.cmake."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "CMake" / "StarboardSwitchVersion.cmake"


def _find_cmake() -> list[str] | None:
    exe = shutil.which("cmake")
    if exe:
        return [exe]
    return None


class StarboardSwitchVersionCmakeTests(unittest.TestCase):
    def test_module_exists_and_is_pure_ascii(self) -> None:
        self.assertTrue(MODULE_PATH.is_file(), f"missing {MODULE_PATH}")
        raw = MODULE_PATH.read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        self.assertEqual(non_ascii, [], "CMake module must be pure ASCII")
        text = raw.decode("ascii")
        self.assertIn("starboard_compute_switch_dev_version", text)
        self.assertIn("starboard_configure_switch_version", text)
        self.assertIn("SM3DL_SWITCH_NRO_VERSION", text)

    def test_cmake_version_stamping_and_release_override(self) -> None:
        cmake_cmd = _find_cmake()
        if cmake_cmd is None:
            self.skipTest("host cmake not installed")

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Test 1: pure compute helper in script mode (-P).
            script = root / "check_compute.cmake"
            script.write_text(
                f'set(STARBOARD_SWITCH_VERSION_DEFINE_ONLY ON)\n'
                f'include("{MODULE_PATH.as_posix()}")\n'
                f'starboard_compute_switch_dev_version(v1 "0.4.2" "A1B2C3D4")\n'
                f'starboard_compute_switch_dev_version(v2 "1.10.23" "deadbeef")\n'
                f'starboard_compute_switch_dev_version(v3 "0.1.0" "")\n'
                f'message(STATUS "V1=${{v1}}")\n'
                f'message(STATUS "V2=${{v2}}")\n'
                f'message(STATUS "V3=${{v3}}")\n',
                encoding="ascii",
            )
            proc = subprocess.run(cmake_cmd + ["-P", str(script)], capture_output=True, text=True, check=True)
            out = proc.stdout + proc.stderr
            self.assertIn("V1=0.4.2-dev.a1b2c", out)
            self.assertIn("V2=1.10.23-dev.dea", out)  # 15 chars max!
            self.assertIn("V3=0.1.0-dev.local", out)

            # Test 2: real mini project auto-stamps <PROJECT_VERSION>-dev.<5sha>
            # and respects explicit -DSM3DL_SWITCH_NRO_VERSION= for releases.
            proj = root / "proj"
            proj.mkdir()
            (proj / "CMakeLists.txt").write_text(
                f'cmake_minimum_required(VERSION 3.20)\n'
                f'project(DummyPort VERSION 0.4.2 LANGUAGES NONE)\n'
                f'set(CMAKE_SOURCE_DIR_GIT "{REPO_ROOT.as_posix()}")\n'
                f'set(STARBOARD_SWITCH_VERSION_DEFINE_ONLY ON)\n'
                f'include("{MODULE_PATH.as_posix()}")\n'
                f'starboard_configure_switch_version(GIT_DIR "${{CMAKE_SOURCE_DIR_GIT}}")\n'
                f'message(STATUS "STAMPED=${{SM3DL_SWITCH_NRO_VERSION}}")\n',
                encoding="ascii",
            )

            build_dev = root / "build_dev"
            p_dev = subprocess.run(
                cmake_cmd + ["-S", str(proj), "-B", str(build_dev)],
                capture_output=True,
                text=True,
                check=True,
            )
            m = re.search(r"STAMPED=([^\s]+)", p_dev.stdout)
            self.assertIsNotNone(m, p_dev.stdout)
            stamped = m.group(1)
            self.assertLessEqual(len(stamped), 15)
            self.assertRegex(stamped, r"^0\.4\.2-dev\.[0-9a-f]{5}$")

            build_rel = root / "build_rel"
            p_rel = subprocess.run(
                cmake_cmd + ["-S", str(proj), "-B", str(build_rel), "-DSM3DL_SWITCH_NRO_VERSION=0.4.2"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("STAMPED=0.4.2\n", p_rel.stdout)


if __name__ == "__main__":
    unittest.main()
