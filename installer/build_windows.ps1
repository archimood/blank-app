$ErrorActionPreference = "Stop"

Set-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))

python -m pip install --upgrade pyinstaller uv
$uvCommand = Get-Command uv.exe -ErrorAction Stop
$uvPath = $uvCommand.Source

python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --windowed `
  --name RenderStudioSetup `
  --paths . `
  --add-data "streamlit_app.py;app" `
  --add-data "render_core.py;app" `
  --add-data "system_probe.py;app" `
  --add-data "pyproject.toml;app" `
  --add-data "uv.lock;app" `
  --add-data "engines;app/engines" `
  --add-data "models/README.md;app/models" `
  --add-data "LICENSE;app" `
  --add-binary "$($uvPath);tools" `
  installer/bootstrapper.py
