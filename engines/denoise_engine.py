from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np


class DenoiseEngine:
    """Sequential ONNX Runtime engine for NAFNet tiled inference."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.session = None

    def load(self) -> None:
        if self.session is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"NAFNet model not found: {self.model_path}")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Install AI dependencies with: uv sync --extra render-ai"
            ) from exc

        providers: list[str | tuple[str, dict[str, object]]] = []
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {"cudnn_conv_algo_search": "HEURISTIC"},
                )
            )
        providers.append("CPUExecutionProvider")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers,
        )

    def unload(self) -> None:
        self.session = None
        gc.collect()

    @staticmethod
    def _blend_mask(height: int, width: int, overlap: int) -> np.ndarray:
        y = np.ones(height, np.float32)
        x = np.ones(width, np.float32)
        if overlap > 0:
            ramp = np.linspace(0, 1, overlap, endpoint=False, dtype=np.float32)
            y[:overlap], y[-overlap:] = ramp, ramp[::-1]
            x[:overlap], x[-overlap:] = ramp, ramp[::-1]
        return y[:, None] * x[None, :]

    def process(
        self,
        image: np.ndarray,
        tile_size: int = 512,
        overlap: int = 64,
    ) -> np.ndarray:
        self.load()
        if self.session is None:
            raise RuntimeError("Denoise engine did not load")

        model_input = self.session.get_inputs()[0]
        shape = model_input.shape
        fp16 = "float16" in model_input.type
        channels = len(shape) == 4 and shape[1] == 1
        if len(shape) == 4 and all(isinstance(value, int) for value in shape[2:]):
            tile_height, tile_width = int(shape[2]), int(shape[3])
        else:
            tile_height, tile_width = tile_size, tile_size

        if channels:
            work = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[..., None]
        else:
            work = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        work = work.astype(np.float32) / 255.0

        height, width = image.shape[:2]
        padded_height = max(height, tile_height)
        padded_width = max(width, tile_width)
        if work.shape[:2] != (padded_height, padded_width):
            work = np.pad(
                work,
                (
                    (0, padded_height - height),
                    (0, padded_width - width),
                    (0, 0),
                ),
                mode="reflect" if height > 1 and width > 1 else "edge",
            )

        overlap = max(0, min(overlap, tile_height // 4, tile_width // 4))
        stride_y = max(1, tile_height - overlap)
        stride_x = max(1, tile_width - overlap)
        ys = list(range(0, padded_height - tile_height + 1, stride_y))
        xs = list(range(0, padded_width - tile_width + 1, stride_x))
        final_y = max(0, padded_height - tile_height)
        final_x = max(0, padded_width - tile_width)
        if ys[-1:] != [final_y]:
            ys.append(final_y)
        if xs[-1:] != [final_x]:
            xs.append(final_x)

        channels_count = work.shape[2]
        accumulated = np.zeros(
            (padded_height, padded_width, channels_count),
            dtype=np.float32,
        )
        weights = np.zeros(
            (padded_height, padded_width, 1),
            dtype=np.float32,
        )
        mask = self._blend_mask(tile_height, tile_width, overlap)[..., None]

        for y in ys:
            for x in xs:
                tile = work[
                    y : y + tile_height,
                    x : x + tile_width,
                ]
                tensor = np.transpose(tile, (2, 0, 1))[None]
                tensor = tensor.astype(np.float16 if fp16 else np.float32)
                prediction = self.session.run(
                    None,
                    {model_input.name: tensor},
                )[0][0]
                prediction = np.transpose(
                    prediction.astype(np.float32),
                    (1, 2, 0),
                )
                prediction = np.clip(prediction, 0, 1)

                tile_mask = mask.copy()
                accumulated[y : y + tile_height, x : x + tile_width] += (
                    prediction * tile_mask
                )
                weights[y : y + tile_height, x : x + tile_width] += tile_mask

        output = (
            np.clip(
                accumulated / np.maximum(weights, 1e-6),
                0,
                1,
            )[:height, :width]
            * 255
        ).round().astype(np.uint8)
        if channels:
            return cv2.cvtColor(output[..., 0], cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
