# Model Weights

Binary model weights are not committed to this repository.

Expected paths:

- `denoise/nafnet/nafnet_sidd_width32_fp16.onnx`
- `denoise/restormer/` - optional Restormer ONNX weights
- `depth/depth_v2_metric_hypersim_vitb.pth`
- `depth/depth_v2_metric_hypersim_vitl.pth`
- `segmentation/sam2.1_hiera_small.pt`
- `segmentation/sam2.1_hiera_tiny.pt`
- `upscale/realesrgan_x2plus.pth`

The recommended runtime order is:

1. Download only the weights needed for the first test.
2. Run one engine at a time.
3. Verify VRAM usage with `nvidia-smi`.
4. Unload the engine before starting the next one.
