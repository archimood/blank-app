from __future__ import annotations

import gc
from pathlib import Path
from urllib.request import urlopen

import numpy as np


class UpscaleEngine:
    """Real-ESRGAN x2plus inference with sequential model loading."""

    MODEL_URL = (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.1/RealESRGAN_x2plus.pth"
    )

    def __init__(self, model_path: str | Path, tile_size: int = 256) -> None:
        self.model_path = Path(model_path)
        self.tile_size = tile_size
        self.upsampler = None

    def _download_model(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.model_path.with_suffix(
            self.model_path.suffix + ".part"
        )
        try:
            with urlopen(self.MODEL_URL, timeout=30) as response:
                with temporary_path.open("wb") as model_file:
                    while chunk := response.read(1024 * 1024):
                        model_file.write(chunk)
            if temporary_path.stat().st_size == 0:
                raise RuntimeError("Downloaded Real-ESRGAN model is empty.")
            temporary_path.replace(self.model_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def load(self) -> None:
        if self.upsampler is not None:
            return

        try:
            import torch
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except ImportError as exc:
            raise RuntimeError(
                "Install the selected AI profile before using Real-ESRGAN."
            ) from exc

        if not self.model_path.is_file():
            self._download_model()

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=2,
        )
        self.upsampler = RealESRGANer(
            scale=2,
            model_path=str(self.model_path),
            model=model,
            tile=self.tile_size,
            tile_pad=10,
            pre_pad=0,
            half=torch.cuda.is_available(),
        )

    def unload(self) -> None:
        self.upsampler = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def process(self, image: np.ndarray) -> np.ndarray:
        self.load()
        if self.upsampler is None:
            raise RuntimeError("Real-ESRGAN upsampler did not load.")
        output, _ = self.upsampler.enhance(image, outscale=2)
        return output
