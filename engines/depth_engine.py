from __future__ import annotations

import gc

import cv2
import numpy as np
from PIL import Image


class DepthEngine:
    """Depth Anything V2 engine using the Hugging Face pipeline."""

    def __init__(self, model_name: str = "depth-anything/Depth-Anything-V2-Small-hf") -> None:
        self.model_name = model_name
        self.pipeline = None

    def load(self) -> None:
        if self.pipeline is not None:
            return
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install AI dependencies with: uv sync --extra render-ai"
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        self.pipeline = pipeline(
            "depth-estimation",
            model=self.model_name,
            device=device,
        )

    def unload(self) -> None:
        self.pipeline = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def process(self, image: np.ndarray) -> np.ndarray:
        self.load()
        if self.pipeline is None:
            raise RuntimeError("Depth engine did not load")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.pipeline(Image.fromarray(rgb))
        depth = np.asarray(result["depth"], dtype=np.float32)
        return cv2.normalize(
            depth,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)
