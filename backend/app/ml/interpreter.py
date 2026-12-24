"""Seismic inference, SEG-Y / image loading, and attribute extraction."""

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.signal import hilbert

from app.ml.seismic_unet import SeismicUNet

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_MODEL_CACHE: SeismicUNet | None = None


def get_model() -> SeismicUNet:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        model = SeismicUNet()
        weights_path = MODELS_DIR / "seismic_unet.pt"
        if weights_path.exists():
            model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        _MODEL_CACHE = model
    return _MODEL_CACHE


def load_seismic_from_image(image_bytes: bytes, target_size: tuple[int, int] = (128, 128)) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    # Normalize to [-1, 1]
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)
    arr = np.clip(arr / 3.0, -1.0, 1.0)
    return arr


def load_seismic_from_segy(segy_bytes: bytes, target_size: tuple[int, int] = (128, 128)) -> np.ndarray:
    import os
    import segyio
    import tempfile

    tmp = tempfile.NamedTemporaryFile(suffix=".sgy", delete=False)
    try:
        tmp.write(segy_bytes)
        tmp.close()
        with segyio.open(tmp.name, "r", ignore_geometry=True) as f:
            traces = np.stack([f.trace[i] for i in range(min(len(f.trace), 256))], axis=1)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
    # Resize to target_size
    img = Image.fromarray(
        ((traces - traces.min()) / (traces.max() - traces.min() + 1e-6) * 255).astype(np.uint8)
    )
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return arr


def array_to_base64_png(arr: np.ndarray, mode: str = "seismic") -> str:
    """Render a 2D array to a base64 PNG (seismic grayscale or RGBA overlay)."""
    if mode == "seismic":
        norm = np.clip((arr + 1.0) * 0.5, 0.0, 1.0)
        rgb = (norm * 255).astype(np.uint8)
        img = Image.fromarray(rgb, mode="L").convert("RGB")
    else:
        # Colored RGBA overlay
        h, w = arr.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        color_map = {
            "fault": (220, 38, 38),      # Red
            "horizon": (37, 99, 235),    # Blue
            "dhi": (217, 119, 6),        # Amber
        }
        r, g, b = color_map.get(mode, (16, 185, 129))
        rgba[..., 0] = r
        rgba[..., 1] = g
        rgba[..., 2] = b
        rgba[..., 3] = np.clip(arr * 220, 0, 220).astype(np.uint8)
        img = Image.fromarray(rgba, mode="RGBA")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def interpret_seismic(seismic: np.ndarray) -> dict:
    """Run U-Net inference + instantaneous attribute analysis on a 2D seismic section."""
    model = get_model()
    x = torch.from_numpy(seismic[None, None, :, :].astype(np.float32))
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0].numpy()

    fault_prob, horizon_prob, dhi_prob = probs[0], probs[1], probs[2]

    # Instantaneous amplitude (Hilbert envelope)
    analytic = hilbert(seismic, axis=0)
    envelope = np.abs(analytic)
    rms_profile = np.sqrt(np.mean(seismic ** 2, axis=1))

    fault_coverage = float((fault_prob >= 0.5).mean() * 100)
    horizon_coverage = float((horizon_prob >= 0.5).mean() * 100)
    dhi_coverage = float((dhi_prob >= 0.5).mean() * 100)

    # Downsample RMS profile to 32 depth bins for chart
    bins = np.array_split(rms_profile, 32)
    rms_chart = [
        {"depth_idx": i * 4, "rms_amplitude": round(float(np.mean(b)), 4)}
        for i, b in enumerate(bins)
    ]

    return {
        "base_image": array_to_base64_png(seismic, mode="seismic"),
        "overlays": {
            "faults": array_to_base64_png(fault_prob, mode="fault"),
            "horizons": array_to_base64_png(horizon_prob, mode="horizon"),
            "dhi": array_to_base64_png(dhi_prob, mode="dhi"),
        },
        "summary": {
            "fault_coverage_pct": round(fault_coverage, 2),
            "horizon_continuity_pct": round(horizon_coverage, 2),
            "dhi_anomaly_pct": round(dhi_coverage, 2),
            "max_envelope": round(float(envelope.max()), 3),
            "trap_prospectivity": (
                "HIGH" if dhi_coverage > 1.5 and fault_coverage > 0.8 else
                "MODERATE" if dhi_coverage > 0.5 or fault_coverage > 0.5 else
                "LOW"
            ),
        },
        "rms_profile": rms_chart,
    }
