# Render Studio

Local render-processing application with a Windows x64 setup bootstrapper.

## Build the Windows installer

The Windows 10/11 x64 installer is built by the **Windows installer** GitHub
Actions workflow. Run it manually from the Actions tab or push a `v*` tag, then
download the `RenderStudioSetup-Windows-x64` artifact.

The installer checks Windows version/architecture, CPU threads, system RAM,
NVIDIA GPU/VRAM, and internet access. It asks for confirmation before installing
packages. All profiles install the AI engine libraries. Below 8 GB VRAM (or
without an NVIDIA GPU), PyTorch and ONNX Runtime use CPU builds and the app
selects lightweight settings. At 8–12 GB, CUDA builds and standard settings
are selected. Above 12 GB, CUDA builds and larger Real-ESRGAN tiles are used.

The installer requires internet access. SAM 2.1 downloads its selected Tiny or
Small model from Hugging Face on first use, and Real-ESRGAN downloads the
x2plus weights on first use. NAFNet weights must be supplied separately.
Depth Anything V2 currently uses its configured Small Hugging Face model;
Metric Hypersim ViT-B/ViT-L and Restormer are not wired into the runtime yet.

To build locally on Windows with Python 3.12 x64:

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
