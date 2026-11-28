# Render Studio

Local render-processing application with a Windows x64 setup bootstrapper.

## Build the Windows installer

The Windows 10/11 x64 installer is built by the **Windows installer** GitHub
Actions workflow. Run it manually from the Actions tab or push a `v*` tag, then
download the `RenderStudioSetup-Windows-x64` artifact.

The installer checks Windows version/architecture, CPU threads, system RAM,
NVIDIA GPU/VRAM, and internet access. It asks for confirmation before installing
packages. With less than 8 GB VRAM (or no detected NVIDIA GPU), it installs the
base CPU app. At 8 GB VRAM and above, it also installs the optional AI runtime.
The 8–12 GB and above-12 GB profiles share runtime libraries; model selection
differs, but profile-specific weights are not available in this release.

The installer requires internet access and does not download model weights.
NAFNet weights must be supplied separately; Depth Anything V2 downloads its
configured Hugging Face model when first used. SAM 2.1 and Real-ESRGAN are not
implemented yet.

To build locally on Windows with Python 3.14 x64:

```powershell
./installer/build_windows.ps1
```

## Run from source

```bash
uv sync
uv run streamlit run streamlit_app.py
```

For the optional AI runtime:

```bash
uv sync --extra render-ai
```
