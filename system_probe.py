from __future__ import annotations

import csv
import io
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HardwareReport:
    os_name: str
    os_version: str
    architecture: str
    cpu_name: str
    cpu_threads: int
    ram_gb: float | None
    gpu_name: str | None
    vram_gb: float | None
    vram_tier: str
    ai_runtime_recommended: bool
    internet_available: bool

    def as_dict(self) -> dict[str, str | int | float | bool | None]:
        return asdict(self)


def classify_vram(vram_gb: float | None) -> tuple[str, bool]:
    if vram_gb is None or vram_gb < 8:
        return "light", False
    if vram_gb <= 12:
        return "standard", True
    return "high", True


def _nvidia_smi_path() -> str | None:
    executable = shutil.which("nvidia-smi")
    if executable:
        return executable
    if sys.platform == "win32":
        candidate = os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            "NVIDIA Corporation",
            "NVSMI",
            "nvidia-smi.exe",
        )
        if os.path.isfile(candidate):
            return candidate
    return None


def _detect_nvidia_gpu() -> tuple[str | None, float | None]:
    executable = _nvidia_smi_path()
    if executable is None:
        return None, None

    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, None

    if result.returncode != 0:
        return None, None

    devices: list[tuple[str, float]] = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) < 2:
            continue
        try:
            memory_mib = float(row[1].strip())
        except ValueError:
            continue
        devices.append((row[0].strip(), memory_mib / 1024))

    if not devices:
        return None, None
    return max(devices, key=lambda device: device[1])


def _detect_ram_gb() -> float | None:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullTotalPhys / (1024**3)

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return page_size * page_count / (1024**3)


def _check_internet(timeout: float = 4.0) -> bool:
    request = urllib.request.Request(
        "https://pypi.org/simple/",
        headers={"User-Agent": "RenderStudio-Setup/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(1)
            return 200 <= response.status < 400
    except (OSError, TimeoutError):
        return False


def detect_hardware() -> HardwareReport:
    gpu_name, vram_gb = _detect_nvidia_gpu()
    tier, ai_runtime_recommended = classify_vram(vram_gb)
    return HardwareReport(
        os_name=platform.system(),
        os_version=platform.release(),
        architecture=platform.machine(),
        cpu_name=platform.processor() or "Unknown",
        cpu_threads=os.cpu_count() or 1,
        ram_gb=_detect_ram_gb(),
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2) if vram_gb is not None else None,
        vram_tier=tier,
        ai_runtime_recommended=ai_runtime_recommended,
        internet_available=_check_internet(),
    )


def is_supported_windows_x64(report: HardwareReport) -> bool:
    return (
        report.os_name == "Windows"
        and report.os_version in {"10", "11"}
        and report.architecture.lower() in {"amd64", "x86_64"}
    )
