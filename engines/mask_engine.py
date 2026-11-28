from __future__ import annotations

import gc

import cv2
import numpy as np
from PIL import Image


class MaskEngine:
    """SAM 2.1 automatic image segmentation through Transformers."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.generator = None

    def load(self) -> None:
        if self.generator is not None:
            return
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install the selected AI profile before using SAM 2.1."
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        self.generator = pipeline(
            "mask-generation",
            model=self.model_name,
            device=device,
            torch_dtype=torch.float16 if device >= 0 else torch.float32,
        )

    def unload(self) -> None:
        self.generator = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def process(self, image: np.ndarray) -> np.ndarray:
        self.load()
        if self.generator is None:
            raise RuntimeError("SAM 2.1 generator did not load.")

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        prediction = self.generator(
            Image.fromarray(rgb),
            points_per_batch=16,
        )
        masks = prediction.get("masks", [])
        if not masks:
            raise RuntimeError("SAM 2.1 did not return any masks.")

        overlay = image.copy()
        colors = (
            (255, 96, 96),
            (96, 190, 255),
            (110, 220, 140),
            (220, 130, 255),
            (255, 200, 80),
        )
        for index, mask in enumerate(masks[:40]):
            if hasattr(mask, "detach"):
                mask = mask.detach().cpu().numpy()
            mask_array = np.asarray(mask, dtype=np.uint8)
            if mask_array.shape != image.shape[:2]:
                mask_array = cv2.resize(
                    mask_array,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            selected = mask_array > 0
            color = np.asarray(colors[index % len(colors)], dtype=np.uint8)
            overlay[selected] = (
                0.62 * overlay[selected].astype(np.float32)
                + 0.38 * color
            ).astype(np.uint8)
        return overlay
