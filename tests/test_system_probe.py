from types import SimpleNamespace

import system_probe
from system_probe import HardwareReport, classify_vram, is_supported_windows_x64


def test_vram_profile_boundaries():
    assert classify_vram(None) == ("light", False)
    assert classify_vram(7.99) == ("light", False)
    assert classify_vram(8) == ("standard", True)
    assert classify_vram(12) == ("standard", True)
    assert classify_vram(12.01) == ("high", True)


def test_uses_the_gpu_with_the_most_vram(monkeypatch):
    monkeypatch.setattr(system_probe, "_nvidia_smi_path", lambda: "nvidia-smi")
    monkeypatch.setattr(
        system_probe.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=(
                "NVIDIA GeForce GTX 1050 Ti, 4096\n"
                "NVIDIA GeForce RTX 2080 Ti, 11264\n"
            ),
        ),
    )

    assert system_probe._detect_nvidia_gpu() == (
        "NVIDIA GeForce RTX 2080 Ti",
        11.0,
    )


def test_supported_windows_versions_are_x64_only():
    base = HardwareReport(
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        cpu_name="Test CPU",
        cpu_threads=8,
        ram_gb=16,
        gpu_name="RTX",
        vram_gb=8,
        vram_tier="standard",
        ai_runtime_recommended=True,
        internet_available=True,
    )
    assert is_supported_windows_x64(base)
    assert not is_supported_windows_x64(
        HardwareReport(**{**base.as_dict(), "architecture": "x86"})
    )
    assert not is_supported_windows_x64(
        HardwareReport(**{**base.as_dict(), "os_version": "8.1"})
    )
