from __future__ import annotations

import gc
from pathlib import Path

import numpy as np


class MaskEngine:
    """SAM 2.1 segmentation engine; model weights are loaded explicitly."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.predictor = None

    def load(self) -> None:
        if self.predictor is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"SAM 2.1 model not found: {self.model_path}"
            )
        raise RuntimeError(
            "SAM 2.1 runtime is not initialized. Install a SAM 2.1 package "
            "and configure SAM2ImagePredictor before processing."
        )

    def unload(self) -> None:
        self.predictor = None
        gc.collect()

    def process(self, image: np.ndarray) -> np.ndarray:
        self.load()
        raise RuntimeError("SAM 2.1 processing is not initialized")
