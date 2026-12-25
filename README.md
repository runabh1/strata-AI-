# STRATA-AI
**STRATA-AI** is an AI-assisted seismic interpretation studio that performs multi-task segmentation for faults, horizons, and direct hydrocarbon indicators (DHI bright spots). It includes a React interface, a Streamlit interface, a FastAPI backend, and a PyTorch U-Net model.
The project accepts uploaded SEG-Y or seismic images and can also run against bundled F3 Netherlands SEG-Y and synthetic sample sections.
## Features
- Multi-task 2D U-Net segmentation for:
  - Faults
  - Horizons
  - DHI bright spots
- SEG-Y (`.sgy`, `.segy`) and image (`.png`, `.jpg`, `.jpeg`) uploads
- Toggleable interpretation overlays with adjustable opacity
- Fault density, horizon continuity, DHI anomaly, and RMS amplitude summaries
- Hilbert-envelope-based amplitude profiling
- Built-in synthetic seismic samples
- Included F3 Netherlands North Sea SEG-Y sample
- React and Streamlit frontends
- FastAPI inference and metrics endpoints
## Screens
### Interpretation Studio
- Select a built-in sample or upload a seismic section
- Run model inference
- Toggle the fault, horizon, and DHI layers independently
- Review coverage metrics and the RMS amplitude depth profile
- Track the current trap-prospectivity classification
### Model Validation
- View held-out validation metrics for each segmentation head
- Compare IoU, Dice/F1, and pixel accuracy
## Architecture
```text
React (Vite)  ─┐
               ├─> FastAPI ─> SeismicUNet ─> Segmentation overlays
Streamlit     ─┘        │
                        └─> SEG-Y or image loader
                             RMS / Hilbert amplitude analysis
```
The core model is a lightweight 2D U-Net with three output heads:
```text
Input: 128 x 128 seismic section
Output: 3 x 128 x 128 probability maps
```
The model predicts fault, horizon, and DHI maps in a single forward pass.
## Repository layout
```text
.
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI application
│   │   └── ml/
│   │       ├── interpreter.py    # Inference and attribute extraction
│   │       ├── seismic_unet.py   # PyTorch U-Net
│   │       └── synthetic_seismic.py
│   ├── data/                     # Bundled SEG-Y and image samples
│   ├── models/
│   │   ├── seismic_unet.pt       # Trained model weights
│   │   └── metrics.json
│   ├── scripts/
│   │   ├── train_seismic_unet.py
│   │   ├── train_f3_netherlands.py
│   │   └── finetune_real_segy.py
│   └── requirements.txt
├── frontend/
│   ├── src/App.jsx               # React interface
│   └── package.json
├── streamlit_app.py              # Streamlit interface
├── requirements.txt              # Streamlit dependencies
└── STRATA_AI_Technical_Report.pdf
```
## Prerequisites
- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Optional: CUDA-compatible GPU and PyTorch CUDA build
## Installation
Create and activate a Python virtual environment from the repository root:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```
Install the React dependencies:
```bash
cd frontend
npm install
cd ..
```
## Run with the FastAPI backend and React frontend
Start the API from the repository root:
```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
The API documentation will be available at:
- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>
In a second terminal, start the React development server:
```bash
cd frontend
npm run dev
```
Open the URL printed by Vite, normally <http://localhost:5173>.
The frontend uses `VITE_API_URL` when set; otherwise it calls `http://127.0.0.1:8000`.
```bash
VITE_API_URL=http://127.0.0.1:8000 npm run dev
```
## Run the Streamlit edition
From the repository root:
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Streamlit loads the model and performs inference locally, so no separate backend process is required.
## API
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | API health status |
| `GET` | `/api/sample-sections` | List built-in sample sections |
| `GET` | `/api/metrics` | Return model validation metrics |
| `POST` | `/api/interpret` | Interpret a sample or upload |
Interpret a built-in sample:
```bash
curl -X POST \
  -F "sample_id=fault_dhi_01" \
  http://127.0.0.1:8000/api/interpret
```
Upload a PNG or SEG-Y file:
```bash
curl -X POST \
  -F "file=@backend/data/f3_netherlands.sgy" \
  http://127.0.0.1:8000/api/interpret
```
The response contains Base64-encoded PNG overlays, a summary, an RMS profile, and the source name.
## Training
Train the model with synthetic seismic sections:
```bash
cd backend
python scripts/train_seismic_unet.py
```
Train or fine-tune against the bundled Netherlands F3 SEG-Y data:
```bash
cd backend
python scripts/train_f3_netherlands.py
```
Additional SEG-Y domain adaptation is available through:
```bash
cd backend
python scripts/finetune_real_segy.py
```
Training writes the weights and metrics to:
```text
backend/models/seismic_unet.pt
backend/models/metrics.json
```
## Validation metrics
The bundled F3 Netherlands model reports the following held-out metrics:
| Segmentation head | IoU | Dice / F1 | Pixel accuracy |
|---|---:|---:|---:|
| Faults | 58.48% | 73.80% | 95.43% |
| Horizons | 82.11% | 90.18% | 95.52% |
| DHI bright spots | 55.08% | 71.04% | 97.39% |
These metrics reflect 160 training patches and 40 validation patches across 8 epochs. Final metric values may differ if the model is retrained.
## Important limitations
- Uploaded seismic images are resized to `128 x 128`.
- Uploaded SEG-Y volumes are parsed without strict geometry constraints and are displayed as a 2D trace section.
- Fault, horizon, and DHI masks may be synthetic or physics-pseudo-labeled rather than manually interpreted ground truth.
- Coverage percentages and prospectivity classifications are screening indicators, not geological determinations.
- Results should be reviewed by qualified geoscience professionals and are not a substitute for established interpretation workflows.
