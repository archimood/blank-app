from __future__ import annotations

import cv2
import numpy as np


class LightingEngine:
    """CPU-only OpenCV and NumPy lighting adjustments."""

    def adjust(
        self,
        image: np.ndarray,
        exposure: float = 0.0,
        contrast: float = 1.0,
        brightness: float = 0.0,
        saturation: float = 1.0,
    ) -> np.ndarray:
        output = image.astype(np.float32)
        output *= 2.0**exposure
        output = (output - 127.5) * contrast + 127.5 + brightness

        hsv = cv2.cvtColor(
            np.clip(output, 0, 255).astype(np.uint8),
            cv2.COLOR_BGR2HSV,
        ).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
