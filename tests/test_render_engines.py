import cv2
import numpy as np

from engines.camera_engine import CameraEngine
from engines.lighting_engine import LightingEngine
from render_core import RenderPipeline


def test_camera_perspective_preserves_image_shape():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    points = np.array([[10, 10], [310, 10], [310, 230], [10, 230]])
    engine = CameraEngine()

    result = engine.perspective(image, points, points)

    assert result.shape == image.shape


def test_lighting_returns_valid_bgr_image():
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    engine = LightingEngine()

    result = engine.adjust(image, exposure=0.0, contrast=1.0)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.min() >= 0
    assert result.max() <= 255


def test_render_pipeline_rejects_missing_step():
    pipeline = RenderPipeline()
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    try:
        pipeline.process(image)
    except ValueError as exc:
        assert "Enable at least one" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_decode_rejects_invalid_image():
    try:
        RenderPipeline.decode(b"not an image")
    except ValueError as exc:
        assert "Could not decode" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
