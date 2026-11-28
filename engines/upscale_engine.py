from __future__ import annotations

import gc
from pathlib import Path

import numpy as np


class UpscaleEngine:
    """Real-ESRGAN engine placeholder with explicit model resolution."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.upsampler = None

    def load(self) -> None:
        if self.upsampler is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Real-ESRGAN model not found: {self.model_path}"
            )
        raise RuntimeError(
            "Real-ESRGAN runtime is not initialized. Install the Real-ESRGAN "
            "package and configure the x2plus model."
        )

    def unload(self) -> None:
        self.upsampler = None
        gc.collect()

    def process(self, image: np.ndarray) -> np.ndarray:
        self.load()
        raise RuntimeError("Real-ESRGAN processing is not initialized")
