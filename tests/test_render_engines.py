from io import BytesIO

import cv2
import numpy as np

from engines import upscale_engine
from engines.camera_engine import CameraEngine
from engines.lighting_engine import LightingEngine
from engines.mask_engine import MaskEngine
from engines.upscale_engine import UpscaleEngine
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


def test_pipeline_selects_engine_settings_for_vram_tier():
    light = RenderPipeline(profile="light")
    standard = RenderPipeline(profile="standard")
    high = RenderPipeline(profile="high")

    assert light.mask.model_name.endswith("hiera-tiny")
    assert standard.mask.model_name.endswith("hiera-small")
    assert high.mask.model_name.endswith("hiera-small")
    assert (
        light.upscale.tile_size
        < standard.upscale.tile_size
        < high.upscale.tile_size
    )


def test_decode_rejects_invalid_image():
    try:
        RenderPipeline.decode(b"not an image")
    except ValueError as exc:
        assert "Could not decode" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_sam_overlay_uses_returned_masks():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 1
    engine = MaskEngine("test-model")

    class FakeGenerator:
        def __call__(self, source, points_per_batch):
            assert source.size == (8, 8)
            assert points_per_batch == 16
            return {"masks": [mask]}

    engine.generator = FakeGenerator()

    result = engine.process(image)

    assert result.shape == image.shape
    assert np.any(result[:4, :4] != image[:4, :4])
    assert np.array_equal(result[4:, 4:], image[4:, 4:])


def test_realesrgan_returns_upscaled_image():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    engine = UpscaleEngine("unused.pth")

    class FakeUpsampler:
        def enhance(self, value, outscale):
            assert outscale == 2
            return cv2.resize(value, None, fx=2, fy=2), None

    engine.upsampler = FakeUpsampler()

    result = engine.process(image)

    assert result.shape == (16, 16, 3)


def test_realesrgan_download_writes_model_atomically(tmp_path, monkeypatch):
    requested_urls = []

    def fake_urlopen(url, timeout):
        requested_urls.append((url, timeout))
        return BytesIO(b"model weights")

    monkeypatch.setattr(upscale_engine, "urlopen", fake_urlopen)
    model_path = tmp_path / "weights" / "realesrgan.pth"
    engine = UpscaleEngine(model_path)

    engine._download_model()

    assert model_path.read_bytes() == b"model weights"
    assert not model_path.with_suffix(".pth.part").exists()
    assert requested_urls == [(engine.MODEL_URL, 30)]
