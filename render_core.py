from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from engines import (
    CameraEngine,
    DenoiseEngine,
    DepthEngine,
    LightingEngine,
    MaskEngine,
    UpscaleEngine,
)


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"


class RenderPipeline:
    """Runs selected engines sequentially and unloads each model afterward."""

    def __init__(
        self,
        max_pixels: int = 60_000_000,
        profile: str | None = None,
    ) -> None:
        self.max_pixels = max_pixels
        self.profile = profile or "standard"
        self.denoise = DenoiseEngine(
            MODEL_DIR / "denoise" / "nafnet" / "nafnet_sidd_width32_fp16.onnx"
        )
        self.depth = DepthEngine(
            "depth-anything/Depth-Anything-V2-Small-hf"
        )
        sam_model = (
            "facebook/sam2.1-hiera-tiny"
            if self.profile == "light"
            else "facebook/sam2.1-hiera-small"
        )
        self.mask = MaskEngine(sam_model)
        self.upscale = UpscaleEngine(
            MODEL_DIR / "upscale" / "RealESRGAN_x2plus.pth",
            tile_size={
                "light": 128,
                "standard": 256,
                "high": 512,
            }.get(self.profile, 256),
        )
        self.camera = CameraEngine()
        self.lighting = LightingEngine()

    @staticmethod
    def decode(image_bytes: bytes) -> np.ndarray:
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise ValueError("Could not decode the uploaded image.")
        return image

    @staticmethod
    def encode(
        image: np.ndarray,
        output_path: str | Path,
    ) -> tuple[bytes, Path]:
        path = Path(output_path).expanduser()
        if not path.is_absolute():
            path = APP_DIR / path
        if path.suffix.lower() not in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".tif",
            ".tiff",
        }:
            path = path.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)

        extension = ".jpg" if path.suffix.lower() in {".jpg", ".jpeg"} else path.suffix
        success, encoded = cv2.imencode(extension, image)
        if not success:
            raise RuntimeError("Could not encode the processed image.")
        encoded.tofile(str(path))
        return encoded.tobytes(), path

    def _run_sequential(
        self,
        image: np.ndarray,
        engine: object,
        operation: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        try:
            return operation(image)
        finally:
            unload = getattr(engine, "unload", None)
            if unload is not None:
                unload()
            gc.collect()

    def process(
        self,
        image: np.ndarray,
        *,
        denoise: bool = False,
        depth_edit: bool = False,
        lighting: bool = False,
        upscale: bool = False,
        segmentation: bool = False,
        invert_depth: bool = False,
        dof: float = 0.15,
        shadow: float = 0.11,
        lift: float = 5.0,
        exposure: float = 0.0,
        contrast: float = 1.0,
        brightness: float = 0.0,
        saturation: float = 1.0,
        scale: int = 2,
    ) -> tuple[np.ndarray, list[str]]:
        if image.shape[0] * image.shape[1] > self.max_pixels:
            raise ValueError(
                f"Image exceeds {self.max_pixels // 1_000_000} megapixels."
            )

        output = image.copy()
        steps: list[str] = []
        if denoise:
            output = self._run_sequential(
                output,
                self.denoise,
                lambda value: self.denoise.process(value),
            )
            steps.append("NAFNet denoise")
        if depth_edit:
            def apply_depth(value: np.ndarray) -> np.ndarray:
                depth = self.depth.process(value)
                return self.camera.apply_depth(
                    value,
                    depth,
                    dof=dof,
                    shadow=shadow,
                    lift=lift,
                    invert=invert_depth,
                )

            output = self._run_sequential(output, self.depth, apply_depth)
            steps.append("Depth Anything V2 + OpenCV camera")
        if lighting:
            output = self.lighting.adjust(
                output,
                exposure=exposure,
                contrast=contrast,
                brightness=brightness,
                saturation=saturation,
            )
            steps.append("OpenCV + NumPy lighting")
        if segmentation:
            output = self._run_sequential(
                output,
                self.mask,
                lambda value: self.mask.process(value),
            )
            steps.append("SAM 2.1 segmentation")
        if upscale:
            output = self._run_sequential(
                output,
                self.upscale,
                lambda value: self.upscale.process(value),
            )
            steps.append(f"Real-ESRGAN x{scale}")
        if not steps:
            raise ValueError("Enable at least one processing step.")
        return output, steps
