"""Opt-in placement of the trainer on performance cores of hybrid CPUs.

The trainer's per-step policy call is on the critical path of every vector
step, and on an idle i9-13900HX it ran about 1.85x slower on an efficiency
core than on a performance core. Under a full 8-client training load,
however, pinning the trainer to the performance cores made it share
hyper-threaded cores with busy Minecraft threads and slowed training, and a
dedicated core did not beat the unpinned default. ``train.py`` therefore
leaves placement off unless ``--cpu-affinity``/``--process-priority`` ask
for it.

Windows reports each core's ``EfficiencyClass`` (higher is faster) through
``GetLogicalProcessorInformationEx``. Linux exposes Intel hybrid performance
cores in ``/sys/devices/cpu_core/cpus``. Other systems are treated as
non-hybrid, so ``auto`` leaves them unchanged.
"""

from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path
from typing import Any

import psutil

AFFINITY_CHOICES_HELP = "auto, none, or a CPU list such as 0-7,12"
PRIORITIES = ("normal", "above_normal", "high")

_RELATION_PROCESSOR_CORE = 0
_ERROR_INSUFFICIENT_BUFFER = 122
# SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship, Size (DWORD each),
# then PROCESSOR_RELATIONSHIP: Flags, EfficiencyClass (BYTE), Reserved[20],
# GroupCount (WORD), and 8-byte-aligned GROUP_AFFINITY {KAFFINITY Mask;
# WORD Group; WORD Reserved[3]} entries.
_EFFICIENCY_CLASS_OFFSET = 9
_GROUP_COUNT_OFFSET = 30
_GROUP_MASK_OFFSET = 32
_GROUP_AFFINITY_SIZE = 16


def parse_cpu_list(text: str) -> list[int]:
    """Parse Linux-style CPU lists such as ``0-3,8,10-11``."""
    cpus: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            first, last = (int(value) for value in part.split("-", 1))
            if first > last:
                raise ValueError(f"invalid CPU range {part!r}")
            cpus.update(range(first, last + 1))
        else:
            cpus.add(int(part))
    if not cpus or min(cpus) < 0:
        raise ValueError(f"invalid CPU list {text!r}")
    return sorted(cpus)


def format_cpu_list(cpus: list[int]) -> str:
    """Compact form of a CPU list, e.g. ``[0, 1, 2, 5]`` -> ``0-2,5``."""
    ranges: list[str] = []
    ordered = sorted(cpus)
    start = previous = ordered[0]
    for cpu in ordered[1:] + [None]:  # type: ignore[list-item]
        if cpu is not None and cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        if cpu is not None:
            start = previous = cpu
    return ",".join(ranges)


def parse_core_records(buffer: bytes) -> dict[int, int]:
    """Map logical CPU index -> EfficiencyClass from RelationProcessorCore records.

    Raises ``ValueError`` for processors outside group 0, which per-process
    affinity masks cannot address.
    """
    classes: dict[int, int] = {}
    offset = 0
    while offset + 8 <= len(buffer):
        relationship, size = struct.unpack_from("<II", buffer, offset)
        if size <= 0:
            break
        if relationship == _RELATION_PROCESSOR_CORE:
            efficiency_class = buffer[offset + _EFFICIENCY_CLASS_OFFSET]
            (group_count,) = struct.unpack_from("<H", buffer, offset + _GROUP_COUNT_OFFSET)
            for group_index in range(group_count):
                mask, group = struct.unpack_from(
                    "<QH",
                    buffer,
                    offset + _GROUP_MASK_OFFSET + group_index * _GROUP_AFFINITY_SIZE,
                )
                if group != 0:
                    raise ValueError("processor groups other than 0 are not supported")
                for bit in range(64):
                    if mask >> bit & 1:
                        classes[bit] = efficiency_class
        offset += size
    return classes


def _windows_efficiency_classes() -> dict[int, int] | None:
    if struct.calcsize("P") != 8:
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = kernel32.GetLogicalProcessorInformationEx
    function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    function.restype = ctypes.c_int
    length = ctypes.c_uint32(0)
    if function(_RELATION_PROCESSOR_CORE, None, ctypes.byref(length)):
        return None
    if ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER:
        return None
    buffer = ctypes.create_string_buffer(length.value)
    if not function(_RELATION_PROCESSOR_CORE, buffer, ctypes.byref(length)):
        return None
    try:
        return parse_core_records(buffer.raw[: length.value])
    except ValueError:
        return None


def performance_core_cpus() -> list[int] | None:
    """Logical CPUs of the fastest core class, or ``None`` when not hybrid."""
    if sys.platform == "win32":
        classes = _windows_efficiency_classes()
        if not classes or len(set(classes.values())) < 2:
            return None
        fastest = max(classes.values())
        return sorted(cpu for cpu, value in classes.items() if value == fastest)
    performance = Path("/sys/devices/cpu_core/cpus")
    if sys.platform.startswith("linux") and performance.exists():
        try:
            return parse_cpu_list(performance.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return None
    return None


def resolve_affinity(setting: str) -> tuple[list[int] | None, str]:
    """Return the CPUs to pin to (``None`` = leave unchanged) and a description."""
    setting = setting.strip().lower()
    if setting == "none":
        return None, "unchanged (requested)"
    if setting == "auto":
        cpus = performance_core_cpus()
        if cpus is None:
            return None, "unchanged (no hybrid performance cores detected)"
        return cpus, f"performance cores {format_cpu_list(cpus)}"
    cpus = parse_cpu_list(setting)
    available = psutil.cpu_count(logical=True) or 0
    if available and max(cpus) >= available:
        raise ValueError(f"CPU {max(cpus)} does not exist; this machine has {available}")
    return cpus, f"CPUs {format_cpu_list(cpus)} (requested)"


def _priority_class(priority: str) -> Any:
    if sys.platform == "win32":
        return {
            "normal": psutil.NORMAL_PRIORITY_CLASS,
            "above_normal": psutil.ABOVE_NORMAL_PRIORITY_CLASS,
            "high": psutil.HIGH_PRIORITY_CLASS,
        }[priority]
    return {"normal": 0, "above_normal": -5, "high": -10}[priority]


def apply_process_placement(affinity: str, priority: str) -> dict[str, str]:
    """Pin and prioritize the current process; returns what was applied.

    Call this after worker processes exist: on Windows, child processes inherit
    the parent's affinity mask, and workers should stay free to use every core.
    """
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}")
    process = psutil.Process()
    cpus, affinity_description = resolve_affinity(affinity)
    if cpus is not None:
        process.cpu_affinity(cpus)
    priority_description = priority
    if priority != "normal":
        try:
            process.nice(_priority_class(priority))
        except (psutil.AccessDenied, PermissionError):
            # POSIX needs privileges to raise priority; placement still helps.
            priority_description = f"normal ({priority} not permitted)"
    return {"cpu_affinity": affinity_description, "priority": priority_description}


__all__ = [
    "AFFINITY_CHOICES_HELP",
    "PRIORITIES",
    "apply_process_placement",
    "format_cpu_list",
    "parse_core_records",
    "parse_cpu_list",
    "performance_core_cpus",
    "resolve_affinity",
]
