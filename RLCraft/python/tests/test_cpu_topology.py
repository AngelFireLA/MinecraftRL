import struct
import sys
import unittest
from unittest.mock import MagicMock, patch

import cpu_topology
from cpu_topology import (
    apply_process_placement,
    format_cpu_list,
    parse_core_records,
    parse_cpu_list,
    resolve_affinity,
)


def core_record(efficiency_class: int, mask: int, group: int = 0) -> bytes:
    """One SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX RelationProcessorCore record."""
    body = struct.pack("<BB20sH", 1, efficiency_class, b"\0" * 20, 1)
    body += struct.pack("<QH6s", mask, group, b"\0" * 6)
    return struct.pack("<II", 0, 8 + len(body)) + body


def other_record() -> bytes:
    body = b"\0" * 40
    return struct.pack("<II", 2, 8 + len(body)) + body


class CpuListTest(unittest.TestCase):
    def test_parse_and_format_round_trip(self) -> None:
        self.assertEqual(parse_cpu_list("0-3, 8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(format_cpu_list([0, 1, 2, 3, 8, 10, 11]), "0-3,8,10-11")
        self.assertEqual(format_cpu_list([5]), "5")

    def test_rejects_invalid_lists(self) -> None:
        for text in ("", "3-1", "-2", "a"):
            with self.assertRaises(ValueError, msg=text):
                parse_cpu_list(text)


class CoreRecordTest(unittest.TestCase):
    def test_hybrid_layout_maps_hyperthreads_to_core_classes(self) -> None:
        # Two hyper-threaded P-cores (class 1) and two E-cores (class 0),
        # with an unrelated cache record in between.
        buffer = (
            core_record(1, 0b0011)
            + other_record()
            + core_record(1, 0b1100)
            + core_record(0, 0b10000)
            + core_record(0, 0b100000)
        )
        self.assertEqual(
            parse_core_records(buffer), {0: 1, 1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
        )

    def test_rejects_processor_groups_beyond_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_core_records(core_record(1, 0b1, group=1))

    @unittest.skipUnless(sys.platform == "win32", "Windows topology API")
    def test_windows_api_reports_every_logical_cpu(self) -> None:
        import psutil

        classes = cpu_topology._windows_efficiency_classes()
        self.assertIsNotNone(classes)
        self.assertEqual(len(classes), psutil.cpu_count(logical=True))


class PlacementTest(unittest.TestCase):
    def test_auto_uses_fastest_class_on_hybrid_cpus(self) -> None:
        with patch.object(sys, "platform", "win32"), patch.object(
            cpu_topology, "_windows_efficiency_classes",
            return_value={0: 1, 1: 1, 2: 0, 3: 0},
        ):
            self.assertEqual(
                resolve_affinity("auto"), ([0, 1], "performance cores 0-1")
            )

    def test_auto_leaves_uniform_cpus_unchanged(self) -> None:
        with patch.object(sys, "platform", "win32"), patch.object(
            cpu_topology, "_windows_efficiency_classes", return_value={0: 0, 1: 0}
        ):
            cpus, description = resolve_affinity("auto")
        self.assertIsNone(cpus)
        self.assertIn("no hybrid", description)

    def test_explicit_lists_are_validated(self) -> None:
        with patch.object(cpu_topology.psutil, "cpu_count", return_value=8):
            self.assertEqual(resolve_affinity("0-1,6")[0], [0, 1, 6])
            with self.assertRaisesRegex(ValueError, "does not exist"):
                resolve_affinity("0-8")
        self.assertEqual(resolve_affinity("none"), (None, "unchanged (requested)"))

    def test_apply_pins_and_raises_priority(self) -> None:
        process = MagicMock()
        with patch.object(cpu_topology.psutil, "Process", return_value=process), patch.object(
            cpu_topology, "resolve_affinity", return_value=([0, 1], "performance cores 0-1")
        ):
            applied = apply_process_placement("auto", "above_normal")
        process.cpu_affinity.assert_called_once_with([0, 1])
        process.nice.assert_called_once()
        self.assertEqual(
            applied, {"cpu_affinity": "performance cores 0-1", "priority": "above_normal"}
        )

    def test_apply_reports_denied_priority(self) -> None:
        process = MagicMock()
        process.nice.side_effect = PermissionError
        with patch.object(cpu_topology.psutil, "Process", return_value=process):
            applied = apply_process_placement("none", "high")
        process.cpu_affinity.assert_not_called()
        self.assertEqual(applied["priority"], "normal (high not permitted)")


if __name__ == "__main__":
    unittest.main()
