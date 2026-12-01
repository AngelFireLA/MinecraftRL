"""Checks the launcher-side half of keeping each instance's void world loadable."""

import gzip
import importlib.util
import re
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_matrix import CLIENT_QUIT_TIMEOUT_SECONDS

REPOSITORY = Path(__file__).resolve().parents[3]
HEADLESS = REPOSITORY / "HeadlessMC"
SHUTDOWN_JAVA = (
    REPOSITORY
    / "RLCraft/src/main/java/com/minecraftrl/world/IntegratedServerShutdown.java"
)


def load_void_world_template():
    path = HEADLESS / "template" / "create_void_world.py"
    spec = importlib.util.spec_from_file_location("create_void_world", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_level_data(path: Path) -> dict[str, object]:
    """Decode the scalar fields of a level.dat's Data compound."""
    payload = gzip.decompress(path.read_bytes())

    def name_at(offset: int) -> tuple[str, int]:
        (length,) = struct.unpack_from(">H", payload, offset)
        return payload[offset + 2 : offset + 2 + length].decode(), offset + 2 + length

    def compound_at(offset: int) -> tuple[dict[str, object], int]:
        values: dict[str, object] = {}
        while True:
            kind = payload[offset]
            offset += 1
            if kind == 0:
                return values, offset
            name, offset = name_at(offset)
            if kind == 1:
                values[name], offset = payload[offset], offset + 1
            elif kind == 3:
                (values[name],), offset = struct.unpack_from(">i", payload, offset), offset + 4
            elif kind == 8:
                values[name], offset = name_at(offset)
            elif kind == 10:
                values[name], offset = compound_at(offset)
            else:
                raise ValueError(f"unexpected NBT tag {kind} for {name}")

    assert payload[0] == 10, "level.dat root must be a compound"
    _, offset = name_at(1)
    root, _ = compound_at(offset)
    data = root["Data"]
    assert isinstance(data, dict)
    return data


class VoidWorldTemplateTest(unittest.TestCase):
    def test_template_writes_the_void_preset_the_mod_accepts(self) -> None:
        template = load_void_world_template()
        with TemporaryDirectory() as directory:
            world = Path(directory) / "void"
            template.create_world(world)
            data = read_level_data(world / "level.dat")
        # WorldSaveGuard.isVoidGenerator accepts flat worlds whose layers are all air.
        self.assertEqual(data["generatorName"], "flat")
        self.assertEqual(data["generatorOptions"], "3;minecraft:air;1;")
        self.assertEqual(data["version"], 19133)

    def test_harness_waits_longer_than_the_mod_waits_for_a_save(self) -> None:
        source = SHUTDOWN_JAVA.read_text(encoding="utf-8")
        match = re.search(r"SAVE_TIMEOUT_MILLIS\s*=\s*([\d_]+)L", source)
        self.assertIsNotNone(match, "SAVE_TIMEOUT_MILLIS not found")
        assert match is not None
        save_timeout_seconds = int(match.group(1).replace("_", "")) / 1000.0
        # Killing a client before its own bounded save wait expires could cut a save short.
        self.assertGreater(CLIENT_QUIT_TIMEOUT_SECONDS, save_timeout_seconds + 5.0)


@unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"),
                     "Repair-MissingWorld is a Windows PowerShell launcher helper")
class RepairMissingWorldTest(unittest.TestCase):
    def repair(self, instance: Path) -> subprocess.CompletedProcess[str]:
        helpers = HEADLESS / "Runtime-Helpers.ps1"
        command = (
            "$ErrorActionPreference = 'Stop'; "
            f". '{helpers}'; "
            f"$moved = Repair-MissingWorld -InstanceDirectory '{instance}' -World 'void' "
            f"-Python '{sys.executable}'; "
            "if ($moved) { Write-Output \"moved=$moved\" }"
        )
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_world_without_any_level_file_is_moved_aside_and_regenerated(self) -> None:
        with TemporaryDirectory() as directory:
            instance = Path(directory)
            world = instance / "saves" / "void"
            # The 2026-12-01 layout: only level.dat_mcr, region and playerdata survived.
            (world / "region").mkdir(parents=True)
            (world / "playerdata").mkdir()
            (world / "level.dat_mcr").write_bytes(b"old backup")
            result = self.repair(instance)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = read_level_data(world / "level.dat")
            self.assertEqual(data["generatorOptions"], "3;minecraft:air;1;")
            broken = [path for path in instance.iterdir() if path.name.startswith("void-broken-")]
            self.assertEqual(len(broken), 1, result.stdout)
            self.assertTrue((broken[0] / "level.dat_mcr").is_file())
            self.assertIn(f"moved={broken[0]}", result.stdout)

    def test_missing_world_directory_is_generated(self) -> None:
        with TemporaryDirectory() as directory:
            instance = Path(directory)
            result = self.repair(instance)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((instance / "saves" / "void" / "level.dat").is_file())
            self.assertNotIn("moved=", result.stdout)

    def test_world_with_a_backup_level_file_is_left_for_the_mod(self) -> None:
        for survivor in ("level.dat", "level.dat_new", "level.dat_old"):
            with self.subTest(survivor=survivor), TemporaryDirectory() as directory:
                instance = Path(directory)
                world = instance / "saves" / "void"
                world.mkdir(parents=True)
                (world / survivor).write_bytes(b"kept")
                result = self.repair(instance)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(sorted(path.name for path in world.iterdir()), [survivor])
                self.assertEqual(sorted(path.name for path in instance.iterdir()), ["saves"])


if __name__ == "__main__":
    unittest.main()
