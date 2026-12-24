import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.interpreter import (
    interpret_seismic,
    load_seismic_from_image,
    load_seismic_from_segy,
)
from app.ml.synthetic_seismic import generate_seismic_sample

st.set_page_config(
    page_title="STRATA-AI — Seismic Interpretation Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light-mode Industrial Subsurface HUD styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');
    .stApp { background-color: #f7f6f2; color: #14171a; font-family: 'Inter', sans-serif; }
    section[data-testid="stSidebar"] { background-color: #f4f3ef; border-right: 1px solid #e4e1d8; }
    .hud-card {
        background: #ffffff; border: 1px solid #e4e1d8; border-radius: 12px;
        padding: 16px 18px; margin-bottom: 12px;
    }
    .hud-chip {
        font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 3px 8px;
        border-radius: 5px; background: #f1efe9; border: 1px solid #e4e1d8;
        color: #5a626a; display: inline-block;
    }
    .metric-val { font-family: 'JetBrains Mono', monospace; font-size: 24px; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLES = {
    "F3 Netherlands — Real North Sea SEG-Y": {"segy_path": BACKEND_DIR / "data" / "f3_netherlands.sgy"},
    "Inline 1042 — Faulted Anticline + DHI": {"seed": 101, "has_fault": True, "has_dhi": True},
    "Crossline 884 — Bright Spot Anomaly": {"seed": 202, "has_fault": False, "has_dhi": True},
    "Inline 2110 — Normal Fault Trap": {"seed": 303, "has_fault": True, "has_dhi": False},
}


def b64_to_rgba(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def compose_seismic(result: dict, show_faults: bool, show_horizons: bool, show_dhi: bool, opacity: float) -> Image.Image:
    base = b64_to_rgba(result["base_image"])
    for key, enabled in [("horizons", show_horizons), ("faults", show_faults), ("dhi", show_dhi)]:
        if enabled:
            layer = b64_to_rgba(result["overlays"][key])
            r, g, b, a = layer.split()
            a = a.point(lambda p: int(p * opacity))
            layer = Image.merge("RGBA", (r, g, b, a))
            base = Image.alpha_composite(base, layer)
    return base


with st.sidebar:
    st.markdown("<div class='hud-chip'>SURFACE 01</div>", unsafe_allow_html=True)
    st.markdown("## STRATA-AI\n**SEISMIC STUDIO**")
    st.divider()
    page = st.radio("Navigation", ["01 · Interpretation Studio", "02 · Model Validation"], label_visibility="collapsed")
    st.divider()
    st.caption("U-NET MULTI-TASK · FAULTS / HORIZONS / DHI")

if page.startswith("01"):
    st.markdown("<span class='hud-chip'>MULTI-TASK 2D U-NET · MODULE SEC-01</span>", unsafe_allow_html=True)
    st.title("Seismic Interpretation Studio")

    col_sel, col_up = st.columns([2, 2])
    with col_sel:
        selected_name = st.selectbox("Survey / Sample Section", list(SAMPLES.keys()))
    with col_up:
        uploaded = st.file_uploader("Upload SEG-Y / PNG", type=["sgy", "segy", "png", "jpg", "jpeg"])

    if uploaded is not None:
        raw = uploaded.read()
        if uploaded.name.lower().endswith((".sgy", ".segy")):
            seismic = load_seismic_from_segy(raw)
        else:
            seismic = load_seismic_from_image(raw)
    else:
        cfg = SAMPLES[selected_name]
        if "segy_path" in cfg:
            with open(cfg["segy_path"], "rb") as f:
                seismic = load_seismic_from_segy(f.read())
        else:
            seismic = generate_seismic_sample(**cfg)["seismic"]

    result = interpret_seismic(seismic)
    summary = result["summary"]

    left, right = st.columns([1.2, 1])
    with left:
        c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1.3])
        show_faults = c1.checkbox("Faults", value=True)
        show_horizons = c2.checkbox("Horizons", value=True)
        show_dhi = c3.checkbox("DHI Bright Spots", value=True)
        opacity = c4.slider("Opacity", 0.1, 1.0, 0.85, 0.05)

        composite = compose_seismic(result, show_faults, show_horizons, show_dhi, opacity)
        st.image(composite, use_container_width=True)

    with right:
        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f"<div class='hud-card'><div class='hud-chip'>FAULT DENSITY</div><div class='metric-val' style='color:#dc2626'>{summary['fault_coverage_pct']}%</div></div>",
            unsafe_allow_html=True,
        )
        m2.markdown(
            f"<div class='hud-card'><div class='hud-chip'>HORIZONS</div><div class='metric-val' style='color:#2563eb'>{summary['horizon_continuity_pct']}%</div></div>",
            unsafe_allow_html=True,
        )
        m3.markdown(
            f"<div class='hud-card'><div class='hud-chip'>DHI ANOMALY</div><div class='metric-val' style='color:#d97706'>{summary['dhi_anomaly_pct']}%</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(f"**RMS Amplitude Depth Profile** &nbsp; <span class='hud-chip'>MAX ENVELOPE: {summary['max_envelope']}</span>", unsafe_allow_html=True)
        rms_vals = [pt["rms_amplitude"] for pt in result["rms_profile"]]
        st.area_chart(rms_vals, height=230)

else:
    st.markdown("<span class='hud-chip'>HELD-OUT BENCHMARK · MODULE SEC-02</span>", unsafe_allow_html=True)
    st.title("Model Validation Metrics")
    metrics_path = BACKEND_DIR / "models" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        cols = st.columns(3)
        for idx, (head, m) in enumerate(metrics.get("heads", {}).items()):
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class='hud-card'>
                        <div class='hud-chip'>SEGMENTATION HEAD</div>
                        <h3>{head.replace('_', ' ').upper()}</h3>
                        <p>IoU: <b>{m['iou']*100:.1f}%</b><br/>
                        Dice / F1: <b>{m['dice_f1']*100:.1f}%</b><br/>
                        Pixel Accuracy: <b>{m['pixel_accuracy']*100:.1f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.warning("metrics.json not found.")
