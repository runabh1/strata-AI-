"""STRATA-AI — FastAPI Backend for AI Seismic Interpretation."""

import json
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml.interpreter import (
    interpret_seismic,
    load_seismic_from_image,
    load_seismic_from_segy,
)
from app.ml.synthetic_seismic import generate_seismic_sample

MODELS_DIR = ROOT_DIR / "models"

app = FastAPI(
    title="STRATA-AI Seismic Interpretation API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_SECTIONS = [
    {"id": "f3_netherlands", "name": "F3 Netherlands — Real North Sea SEG-Y", "segy_path": "data/f3_netherlands.sgy"},
    {"id": "fault_dhi_01", "name": "Inline 1042 — Faulted Anticline + DHI", "seed": 101, "has_fault": True, "has_dhi": True},
    {"id": "strat_pinch_02", "name": "Crossline 884 — Bright Spot Anomaly", "seed": 202, "has_fault": False, "has_dhi": True},
    {"id": "fault_trap_03", "name": "Inline 2110 — Normal Fault Trap", "seed": 303, "has_fault": True, "has_dhi": False},
]


@app.get("/health")
async def health():
    return {"status": "ok", "service": "STRATA-AI Seismic API v1.0"}


@app.get("/api/metrics")
async def get_metrics():
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Model metrics not found. Run training first.")
    with open(metrics_path) as f:
        return json.load(f)


@app.get("/api/sample-sections")
async def list_samples():
    return {"samples": SAMPLE_SECTIONS}


@app.post("/api/interpret")
async def interpret(
    sample_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    try:
        if file is not None:
            raw = await file.read()
            fname = (file.filename or "").lower()
            if fname.endswith((".sgy", ".segy")):
                seismic = load_seismic_from_segy(raw)
            else:
                seismic = load_seismic_from_image(raw)
            source_name = file.filename
        else:
            match = next((s for s in SAMPLE_SECTIONS if s["id"] == sample_id), SAMPLE_SECTIONS[0])
            if "segy_path" in match:
                segy_file = ROOT_DIR / match["segy_path"]
                with open(segy_file, "rb") as f:
                    seismic = load_seismic_from_segy(f.read())
            else:
                generated = generate_seismic_sample(
                    seed=match["seed"],
                    has_fault=match["has_fault"],
                    has_dhi=match["has_dhi"],
                )
                seismic = generated["seismic"]
            source_name = match["name"]

        result = interpret_seismic(seismic)
        result["source_name"] = source_name
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
