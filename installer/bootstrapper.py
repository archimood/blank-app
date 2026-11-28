from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from system_probe import detect_hardware, is_supported_windows_x64


APP_NAME = "Render Studio"
PYTHON_VERSION = "3.12"
PYTORCH_VERSION = "2.7.1"
TORCHVISION_VERSION = "0.22.1"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
PYPI_INDEX = "https://pypi.org/simple"


def _bundle_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[1]


def _install_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("Windows LOCALAPPDATA folder could not be located.")
    return Path(local_app_data) / "Programs" / "Render Studio"


def _run(command: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        check=False,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"Command failed ({result.returncode}): {command[0]}\n{details}"
        )


def _install_ai_runtime(
    uv_exe: Path,
    app_dir: Path,
    profile: str,
) -> None:
    python = app_dir / ".venv" / "Scripts" / "python.exe"
    torch_index = (
        PYTORCH_CPU_INDEX
        if profile == "light"
        else PYTORCH_CUDA_INDEX
    )
    _run(
        [
            str(uv_exe),
            "pip",
            "install",
            "--python",
            str(python),
            "--index-url",
            torch_index,
            "--extra-index-url",
            PYPI_INDEX,
            f"torch=={PYTORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
        ],
        cwd=app_dir,
    )

    runtime_packages = [
        "onnxruntime>=1.20,<1.23"
        if profile == "light"
        else "onnxruntime-gpu>=1.20,<1.23",
        "transformers>=4.57,<5",
        "realesrgan==0.3.0",
        "basicsr==1.4.2",
    ]
    _run(
        [
            str(uv_exe),
            "pip",
            "install",
            "--python",
            str(python),
            "--index-url",
            PYPI_INDEX,
            *runtime_packages,
        ],
        cwd=app_dir,
    )


def _launch_installed_app() -> None:
    install_dir = Path(sys.executable).resolve().parent
    python = install_dir / "app" / ".venv" / "Scripts" / "python.exe"
    app_file = install_dir / "app" / "streamlit_app.py"
    if not python.is_file() or not app_file.is_file():
        messagebox.showerror(
            APP_NAME,
            "Render Studio is not installed correctly. Run the setup file again.",
        )
        return
    subprocess.Popen(
        [
            str(python),
            "-m",
            "streamlit",
            "run",
            str(app_file),
            "--server.address",
            "127.0.0.1",
        ],
        cwd=app_file.parent,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class SetupWindow:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} Setup")
        self.root.geometry("620x520")
        self.root.resizable(False, False)
        self.root.configure(bg="#f7f8fc")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f7f8fc")
        style.configure("TLabel", background="#f7f8fc", foreground="#172033")
        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 22, "bold"),
            foreground="#172033",
        )
        style.configure("Body.TLabel", font=("Segoe UI", 10))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"))

        self.frame = ttk.Frame(self.root, padding=24)
        self.frame.pack(fill="both", expand=True)
        ttk.Label(
            self.frame,
            text="Render Studio",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            self.frame,
            text="Check this PC and install the matching runtime.",
            style="Body.TLabel",
        ).pack(anchor="w", pady=(4, 18))

        self.report = detect_hardware()
        self.status = tk.Text(
            self.frame,
            height=12,
            wrap="word",
            relief="flat",
            bg="#ffffff",
            fg="#344054",
            font=("Segoe UI", 10),
            padx=14,
            pady=12,
        )
        self.status.pack(fill="x")
        self.status.insert("1.0", self._report_text())
        self.status.configure(state="disabled")

        self.progress = ttk.Label(
            self.frame,
            text="AI libraries are large downloads. Model weights are not included.",
            wraplength=560,
            style="Body.TLabel",
        )
        self.progress.pack(anchor="w", pady=(14, 12))

        buttons = ttk.Frame(self.frame)
        buttons.pack(fill="x", side="bottom")
        self.install_button = ttk.Button(
            buttons,
            text="Install",
            style="Primary.TButton",
            command=self._confirm_install,
        )
        self.install_button.pack(side="right")
        self.cancel_button = ttk.Button(
            buttons,
            text="Cancel",
            command=self.root.destroy,
        )
        self.cancel_button.pack(
            side="right",
            padx=(0, 8),
        )

        if not is_supported_windows_x64(self.report):
            self.install_button.configure(state="disabled")
            self.progress.configure(
                text="This installer supports Windows 10/11 64-bit only."
            )
        elif not self.report.internet_available:
            self.install_button.configure(state="disabled")
            self.progress.configure(
                text="Internet access is required to download the runtime."
            )

    def _report_text(self) -> str:
        report = self.report
        gpu = report.gpu_name or "No NVIDIA GPU detected"
        vram = f"{report.vram_gb:.2f} GB" if report.vram_gb is not None else "N/A"
        ram = f"{report.ram_gb:.1f} GB" if report.ram_gb is not None else "N/A"
        tier = {
            "light": "Below 8 GB / CPU-light profile",
            "standard": "8–12 GB / standard AI profile",
            "high": "Above 12 GB / high-memory profile",
        }[report.vram_tier]
        internet = "Available" if report.internet_available else "Unavailable"
        return (
            f"Operating system: {report.os_name} {report.os_version} "
            f"{report.architecture}\n"
            f"Processor: {report.cpu_name} ({report.cpu_threads} threads)\n"
            f"System RAM: {ram}\n"
            f"Graphics card: {gpu}\n"
            f"Dedicated VRAM: {vram}\n"
            f"Selected profile: {tier}\n"
            f"Internet: {internet}\n\n"
            "Below 8 GB or no NVIDIA GPU: install all AI engine libraries "
            "with CPU runtimes and lightweight settings.\n"
            "8–12 GB: install all AI engine libraries with CUDA runtimes "
            "and standard settings.\n"
            "Above 12 GB: install all AI engine libraries with CUDA runtimes "
            "and high-memory settings."
        )

    def _confirm_install(self) -> None:
        profile = self.report.vram_tier
        extra = (
            "\nAI libraries and selected model files may require several "
            "gigabytes of downloads."
            if self.report.ai_runtime_recommended
            else "\nAll AI engine libraries will be installed with CPU "
            "runtimes; processing may be slower."
        )
        if not messagebox.askyesno(
            APP_NAME,
            "Install Render Studio for the detected hardware?"
            f"{extra}\n\nModel weights download only when you select a "
            "model and start processing.",
        ):
            return
        self.install_button.configure(state="disabled")
        self.cancel_button.configure(state="disabled")
        self.progress.configure(text="Installing. Keep this window open...")
        threading.Thread(
            target=self._install_worker,
            args=(profile,),
            daemon=True,
        ).start()

    def _install_worker(self, profile: str) -> None:
        try:
            install_dir = _install_dir()
            app_dir = install_dir / "app"
            bundle = _bundle_dir()
            payload = bundle / "app"
            bundled_uv = bundle / "tools" / "uv.exe"
            if not payload.is_dir() or not bundled_uv.is_file():
                raise RuntimeError("The setup package is missing its app payload.")

            install_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(payload, app_dir, dirs_exist_ok=True)
            uv_exe = install_dir / "uv.exe"
            shutil.copy2(bundled_uv, uv_exe)

            command = [
                str(uv_exe),
                "sync",
                "--project",
                str(app_dir),
                "--locked",
                "--no-dev",
                "--python",
                PYTHON_VERSION,
            ]
            _run(command, cwd=app_dir)
            _install_ai_runtime(uv_exe, app_dir, profile)

            if getattr(sys, "frozen", False):
                shutil.copy2(sys.executable, install_dir / "RenderStudio.exe")

            self.root.after(0, self._install_succeeded)
        except Exception as exc:
            self.root.after(0, lambda error=str(exc): self._install_failed(error))

    def _install_succeeded(self) -> None:
        self.progress.configure(
            text="Installation complete. SAM, Depth, and Real-ESRGAN weights "
            "download on first use; NAFNet weights must be supplied separately."
        )
        if messagebox.askyesno(
            APP_NAME,
            "Installation completed. Launch Render Studio now?",
        ):
            installed_launcher = _install_dir() / "RenderStudio.exe"
            if installed_launcher.is_file():
                subprocess.Popen(
                    [str(installed_launcher), "--launch"],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        self.root.destroy()

    def _install_failed(self, error: str) -> None:
        self.install_button.configure(state="normal")
        self.cancel_button.configure(state="normal")
        self.progress.configure(text="Installation failed.")
        messagebox.showerror(
            APP_NAME,
            f"Installation failed:\n\n{error}",
        )

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    if "--launch" in sys.argv:
        _launch_installed_app()
        return
    SetupWindow().run()


if __name__ == "__main__":
    main()
