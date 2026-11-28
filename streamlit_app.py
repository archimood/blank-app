from __future__ import annotations

import io
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from render_core import RenderPipeline
from system_probe import detect_hardware


st.set_page_config(
    page_title="Render Studio",
    page_icon="🎨",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f7f8fc;
        color: #172033;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e8ebf2;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    .block-container {
        max-width: 1440px;
        padding: 2.5rem 3rem 4rem;
    }
    .studio-hero {
        padding: 0.3rem 0 1.6rem;
    }
    .studio-eyebrow {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        border: 1px solid #e1e5f0;
        border-radius: 999px;
        background: #ffffff;
        color: #6754d8;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .studio-hero h1 {
        margin: 0.85rem 0 0.35rem;
        color: #172033;
        font-size: clamp(2.2rem, 4vw, 3.4rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.08;
    }
    .studio-hero p {
        max-width: 680px;
        margin: 0;
        color: #667085;
        font-size: 1.04rem;
        line-height: 1.7;
    }
    [data-testid="stFileUploaderDropzone"] {
        min-height: 145px;
        border: 1.5px dashed #c9cce0;
        border-radius: 18px;
        background: #ffffff;
        transition: border-color 150ms ease, background 150ms ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #7866e8;
        background: #fbfaff;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        border-radius: 10px;
        font-weight: 650;
    }
    [data-testid="stButton"] button[kind="primary"] {
        min-height: 2.8rem;
        border: 0;
        background: linear-gradient(110deg, #6554d9, #8368ee);
        color: #ffffff;
        box-shadow: 0 8px 20px rgba(101, 84, 217, 0.18);
    }
    [data-testid="stImage"] img {
        border: 1px solid #edf0f5;
        border-radius: 14px;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e8ebf2;
        border-radius: 18px;
        background: #ffffff;
    }
    h2, h3 {
        color: #172033;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="studio-hero">
      <span class="studio-eyebrow">Local Render Workflow</span>
      <h1>Render Studio</h1>
      <p>Refine your render with a focused set of image tools. Drop in an image, choose your processing steps, and compare the result.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(ttl=300, show_spinner=False)
def get_device_report() -> dict[str, str | int | float | bool | None]:
    return detect_hardware().as_dict()


device = get_device_report()
model_dir = Path(__file__).resolve().parent / "models"
has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None
has_depth_runtime = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)
has_upscale_runtime = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("basicsr") is not None
    and importlib.util.find_spec("realesrgan") is not None
)
denoise_ready = (
    has_onnxruntime
    and (
        model_dir
        / "denoise"
        / "nafnet"
        / "nafnet_sidd_width32_fp16.onnx"
    ).is_file()
)

with st.sidebar:
    st.header("Processing")
    st.caption("Choose the steps to apply to your render.")
    with st.expander("Device check", expanded=False):
        gpu_name = device["gpu_name"] or "No NVIDIA GPU detected"
        vram = (
            f"{device['vram_gb']:.2f} GB"
            if isinstance(device["vram_gb"], (int, float))
            else "N/A"
        )
        ram = (
            f"{device['ram_gb']:.1f} GB"
            if isinstance(device["ram_gb"], (int, float))
            else "N/A"
        )
        st.write(f"**GPU:** {gpu_name}")
        st.write(f"**VRAM:** {vram} · **RAM:** {ram}")
        st.write(
            f"**CPU:** {device['cpu_name']} ({device['cpu_threads']} threads)"
        )
        st.write(
            "**Internet:** "
            + ("Available" if device["internet_available"] else "Unavailable")
        )
        st.caption(
            {
                "light": "Profile: under 8 GB VRAM · CPU/light",
                "standard": "Profile: 8–12 GB VRAM · standard AI",
                "high": "Profile: over 12 GB VRAM · high-memory",
            }[str(device["vram_tier"])]
        )

    denoise = st.checkbox("NAFNet Denoise", disabled=not denoise_ready)
    if not denoise_ready:
        st.caption("NAFNet is unavailable until its ONNX runtime and model are installed.")
    depth_edit = st.checkbox("Depth + Camera", disabled=not has_depth_runtime)
    if not has_depth_runtime:
        st.caption("Depth requires the optional AI runtime.")
    lighting = st.checkbox("Lighting")
    segmentation = st.checkbox("SAM 2.1 Segmentation", disabled=not has_depth_runtime)
    if not has_depth_runtime:
        st.caption("SAM 2.1 requires the AI runtime.")
    upscale = st.checkbox("Real-ESRGAN x2plus", disabled=not has_upscale_runtime)
    if not has_upscale_runtime:
        st.caption("Real-ESRGAN requires the AI runtime.")
    elif upscale:
        st.caption("On first use, the x2plus model is downloaded after you start processing.")

    if depth_edit:
        st.subheader("Camera / Depth")
        invert_depth = st.toggle("Invert depth", value=False)
        dof = st.slider("Depth blur", 0.0, 0.40, 0.15, 0.01)
        shadow = st.slider("Shadow depth", 0.0, 0.40, 0.11, 0.01)
        lift = st.slider("Light lift", -20.0, 20.0, 5.0, 1.0)
    else:
        invert_depth = False
        dof = 0.15
        shadow = 0.11
        lift = 5.0

    if lighting:
        st.subheader("Lighting")
        exposure = st.slider("Exposure", -2.0, 2.0, 0.0, 0.1)
        contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.05)
        brightness = st.slider("Brightness", -50.0, 50.0, 0.0, 1.0)
        saturation = st.slider("Saturation", 0.0, 2.0, 1.0, 0.05)
    else:
        exposure = 0.0
        contrast = 1.0
        brightness = 0.0
        saturation = 1.0

uploaded = st.file_uploader(
    "Drop a render here, or browse to upload",
    type=["png", "jpg", "jpeg", "webp", "tif", "tiff"],
)

if uploaded is None:
    st.caption(
        "PNG, JPG, WEBP, and TIFF images are supported. "
        "Model weights are not included in the installer."
    )
    st.stop()

uploaded_bytes = uploaded.getvalue()
image = cv2.imdecode(
    np.frombuffer(uploaded_bytes, dtype=np.uint8),
    cv2.IMREAD_COLOR,
)
if image is None:
    st.error("تعذر قراءة الصورة.")
    st.stop()

before_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
before, after = st.columns(2)
with before:
    with st.container(border=True):
        st.subheader("Original")
        st.caption(f"{image.shape[1]} × {image.shape[0]} px")
        st.image(before_rgb, use_container_width=True)

run_disabled = not any(
    [denoise, depth_edit, lighting, segmentation, upscale]
)

process_button = st.button(
    "✦ Process Image",
    type="primary",
    disabled=run_disabled,
)

with after:
    with st.container(border=True):
        st.subheader("Enhanced preview")
        st.caption("Your processed image will appear here.")
        if not process_button:
            st.image(before_rgb, use_container_width=True)

if process_button:
    pipeline = RenderPipeline(profile=str(device["vram_tier"]))
    try:
        with st.spinner("Processing with sequential GPU/CPU engines..."):
            result, steps = pipeline.process(
                image,
                denoise=denoise,
                depth_edit=depth_edit,
                lighting=lighting,
                segmentation=segmentation,
                upscale=upscale,
                invert_depth=invert_depth,
                dof=dof,
                shadow=shadow,
                lift=lift,
                exposure=exposure,
                contrast=contrast,
                brightness=brightness,
                saturation=saturation,
            )
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        with after:
            with st.container(border=True):
                st.subheader("Enhanced preview")
                st.caption(f"{result.shape[1]} × {result.shape[0]} px")
                st.image(result_rgb, use_container_width=True)
            st.success(" • ".join(steps))

        output_name = f"render_studio_{Path(uploaded.name).stem}.png"
        pil_image = Image.fromarray(result_rgb)
        output_buffer = io.BytesIO()
        pil_image.save(output_buffer, format="PNG")
        st.download_button(
            "Download PNG",
            data=output_buffer.getvalue(),
            file_name=output_name,
            mime="image/png",
        )
    except Exception as exc:
        st.error(str(exc))
